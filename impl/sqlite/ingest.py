"""
RST thicket ingest pipeline.

Text in → spans + triples + embeddings stored in DB.

Pipeline:
  1. Run Feng-Hirst to get EDUs + discourse tree
  2. Walk tree: create EDU spans (leaves) and edu_group spans (internal nodes)
  3. Create a triple for each internal node's relation
  4. Embed each EDU span via the provided Embedder
  5. Store everything

Embedder is pluggable — use StubEmbedder for testing, TransformersEmbedder
for local use, or a remote embedder pointed at Aperture/Obscura.
"""

import re
import struct
import tempfile
import uuid
from typing import Protocol

import sqlite3


# ---------------------------------------------------------------------------
# Embedder interface
# ---------------------------------------------------------------------------

class Embedder(Protocol):
    model_name: str
    dim: int

    def embed(self, text: str) -> list[float]: ...


class StubEmbedder:
    """Zero vectors — for schema/pipeline testing without a model."""
    model_name = "stub"
    dim = 384

    def embed(self, text: str) -> list[float]:
        return [0.0] * self.dim


class TransformersEmbedder:
    """
    Mean-pooled embeddings via HuggingFace transformers.
    Default: all-MiniLM-L6-v2 (384 dim, CPU-friendly).
    """
    def __init__(self, model_id: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from transformers import AutoTokenizer, AutoModel
        import torch
        self._torch = torch
        self.model_name = model_id
        self.dim = 384
        self._tok = AutoTokenizer.from_pretrained(model_id)
        self._model = AutoModel.from_pretrained(model_id)
        self._model.eval()

    def embed(self, text: str) -> list[float]:
        torch = self._torch
        inputs = self._tok(text, return_tensors="pt", truncation=True,
                           max_length=512, padding=True)
        with torch.no_grad():
            out = self._model(**inputs)
        token_emb = out.last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).expand(token_emb.size()).float()
        pooled = torch.sum(token_emb * mask, 1) / torch.clamp(mask.sum(1), min=1e-9)
        normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normed[0].numpy().tolist()


# ---------------------------------------------------------------------------
# Feng-Hirst relation label → (field_name, relation_name)
# Feng-Hirst uses standard RST relation names; we map to our field-scoped types.
# The mapping is intentionally conservative — ambiguous cases go to structural.
# ---------------------------------------------------------------------------

_FH_RELATION_MAP: dict[str, tuple[str, str]] = {
    "Elaboration":       ("structural",  "elaborates"),
    "Background":        ("structural",  "elaborates"),
    "Restatement":       ("structural",  "elaborates"),
    "Summary":           ("structural",  "elaborates"),
    "Joint":             ("structural",  "elaborates"),
    "Same-Unit":         ("structural",  "part_of"),
    "Topic-Comment":     ("structural",  "elaborates"),
    "Topic-Change":      ("structural",  "contrasts_with"),
    "TextualOrganization": ("structural","elaborates"),
    "Cause":             ("causal",      "causes"),
    "Condition":         ("causal",      "enables"),
    "Enablement":        ("causal",      "enables"),
    "Purpose":           ("causal",      "enables"),
    "Manner-Means":      ("causal",      "enables"),
    "Temporal":          ("temporal",    "precedes"),
    "Explanation":       ("epistemic",   "grounds"),
    "Evidence":          ("epistemic",   "grounds"),
    "Attribution":       ("epistemic",   "grounds"),
    "Justify":           ("epistemic",   "supports_claim"),
    "Problem-Solution":  ("epistemic",   "supports_claim"),
    "Question-Answer":   ("epistemic",   "supports_claim"),
    "Contrast":          ("evaluative",  "contrasts_value"),
    "Comparison":        ("evaluative",  "contrasts_value"),
    "Concession":        ("epistemic",   "concedes"),
    "Evaluation":        ("evaluative",  "prefers"),
}

_LABEL_RE = re.compile(r'^(.+?)\[([NS])\]\[([NS])\]$')


def _parse_fh_label(label: str) -> tuple[str, str, str]:
    """
    'Elaboration[N][S]' → ('Elaboration', 'N', 'S')
    Left role is first bracket, right role is second.
    """
    m = _LABEL_RE.match(label)
    if m:
        return m.group(1), m.group(2), m.group(3)
    return label, "N", "S"


def _lookup_relation(db: sqlite3.Connection, field_name: str, rel_name: str):
    row = db.execute("""
        SELECT rt.id, rt.field_id
        FROM relation_type rt
        JOIN semantic_field sf ON sf.id = rt.field_id
        WHERE sf.name = ? AND rt.name = ?
    """, (field_name, rel_name)).fetchone()
    return row


def _pack(v: list[float]) -> bytes:
    return struct.pack(f"{len(v)}f", *v)


def _new_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Core ingest
# ---------------------------------------------------------------------------

def ingest_document(
    db: sqlite3.Connection,
    text: str,
    embedder: Embedder,
    title: str = "",
    source: str = "",
    labeler: str = "feng-hirst",
) -> dict:
    """
    Ingest a text document into the RST thicket DB.

    Returns a summary dict: doc_id, span counts, triple count, embedding count.
    """
    from feng_hirst_parser.parse import DiscourseParser

    outdir = tempfile.mkdtemp(prefix="fh_")
    parser = DiscourseParser(
        verbose=False, skip_parsing=False, global_features=False,
        save_preprocessed_doc=False, output_dir=outdir,
    )

    doc_id = _new_id()
    db.execute(
        "INSERT INTO document VALUES (?, ?, ?, ?)",
        (doc_id, title, source, text),
    )

    pt = parser.parse_from_text(text, doc_id[:8])
    if pt is None:
        db.commit()
        return {"doc_id": doc_id, "spans": 0, "triples": 0, "embeddings": 0}

    edu_count = 0
    group_count = 0
    triple_count = 0
    embedding_count = 0

    # leaf_positions: EDU text → ordinal position in document
    leaves = pt.leaves()
    leaf_pos = {leaf: i for i, leaf in enumerate(leaves)}

    def walk(node, parent_id=None) -> str:
        """
        Recursively walk the parse tree.
        Returns the span_id for this node (EDU leaf or edu_group).
        """
        nonlocal edu_count, group_count, triple_count, embedding_count

        if isinstance(node, str):
            # Leaf EDU
            span_id = _new_id()
            db.execute(
                "INSERT INTO span VALUES (?, ?, ?, ?, ?, ?)",
                (span_id, doc_id, node.strip(), "edu",
                 leaf_pos.get(node, None), parent_id),
            )
            edu_count += 1

            # Embed this EDU
            vec = embedder.embed(node.strip())
            emb_id = _new_id()
            db.execute(
                "INSERT INTO span_embedding VALUES (?, ?, ?, ?)",
                (emb_id, span_id, None, embedder.model_name),
            )
            db.execute(
                "INSERT INTO span_embedding_vec VALUES (?, ?)",
                (emb_id, _pack(vec)),
            )
            embedding_count += 1

            return span_id

        # Single-child node: pass through without creating a group or triple.
        # Happens when Feng-Hirst builds a degenerate root for a single EDU.
        if len(node) == 1:
            return walk(node[0], parent_id=parent_id)

        # Internal node: a relation between two children
        rel_label, left_role, right_role = _parse_fh_label(node.label())

        # Create composite span for this subtree before recursing,
        # so children can reference it as parent
        group_id = _new_id()
        group_content = " ".join(node.leaves())
        db.execute(
            "INSERT INTO span VALUES (?, ?, ?, ?, ?, ?)",
            (group_id, doc_id, group_content.strip(), "edu_group", None, parent_id),
        )
        group_count += 1

        # Recurse into children
        left_id = walk(node[0], parent_id=group_id)
        right_id = walk(node[1], parent_id=group_id)

        # Resolve nucleus/satellite from role labels
        if left_role == "N":
            nucleus_id, satellite_id = left_id, right_id
        else:
            nucleus_id, satellite_id = right_id, left_id

        # Map Feng-Hirst relation to our schema
        field_name, rel_name = _FH_RELATION_MAP.get(
            rel_label, ("structural", "elaborates")
        )
        rel_row = _lookup_relation(db, field_name, rel_name)
        if rel_row is None:
            # Fallback — schema seed may not have this combo
            rel_row = _lookup_relation(db, "structural", "elaborates")

        triple_id = _new_id()
        db.execute(
            "INSERT INTO triple VALUES (?, ?, ?, ?, ?, ?, ?)",
            (triple_id, nucleus_id, satellite_id,
             rel_row["id"], rel_row["field_id"],
             None, labeler),
        )
        triple_count += 1

        return group_id

    walk(pt)
    db.commit()

    return {
        "doc_id":     doc_id,
        "edus":       edu_count,
        "edu_groups": group_count,
        "triples":    triple_count,
        "embeddings": embedding_count,
    }
