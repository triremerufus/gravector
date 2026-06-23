"""
Label pass — bottom-up LLM summarization of edu_group spans.

For each edu_group in a document (post-order: children before parents),
generates a one-sentence rhetorical summary using the group's text,
its children's already-computed labels, and the RST relation connecting them.

Default: Gemma 4 31B on Aperture (192.168.50.26:8000).
Pluggable via the Labeler protocol for testing or alternate endpoints.
"""

import json
import sqlite3
import urllib.request
import uuid
from typing import Protocol


APERTURE_BASE_URL = "http://192.168.50.26:8000/v1"
APERTURE_MODEL    = "google/gemma-4-31B-it"
PROMPT_TYPE       = "rhetorical_summary"


# ---------------------------------------------------------------------------
# Labeler interface
# ---------------------------------------------------------------------------

class Labeler(Protocol):
    model_name: str
    def label(self, prompt: str) -> str: ...


class StubLabeler:
    """Returns a fixed string — for pipeline testing without a model."""
    model_name = "stub"

    def label(self, prompt: str) -> str:
        return "[stub label]"


class ApertureLabeler:
    """Gemma 4 31B on Aperture via OpenAI-compatible vllm endpoint."""
    model_name = APERTURE_MODEL

    def __init__(
        self,
        base_url: str = APERTURE_BASE_URL,
        model: str = APERTURE_MODEL,
        max_tokens: int = 80,
        temperature: float = 0.2,
    ):
        self._url   = base_url.rstrip("/") + "/chat/completions"
        self._model = model
        self._max_tokens = max_tokens
        self._temperature = temperature

    def label(self, prompt: str) -> str:
        body = json.dumps({
            "model":       self._model,
            "messages":    [{"role": "user", "content": prompt}],
            "max_tokens":  self._max_tokens,
            "temperature": self._temperature,
        }).encode()

        req = urllib.request.Request(
            self._url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read())

        return data["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

def _build_prompt(
    group_text: str,
    nucleus_label: str,
    satellite_label: str,
    relation_name: str,
    field_name: str,
) -> str:
    return f"""You are analyzing the rhetorical structure of an argumentative text.

The following passage is a discourse unit. It contains two sub-parts connected by a {field_name} relation called "{relation_name}":

  Nucleus (the central claim or main unit):
    {nucleus_label}

  Satellite (the supporting/qualifying/contrasting unit):
    {satellite_label}

Full text of this passage:
  {group_text}

In one sentence, summarize what this passage is *doing* in the argument — its rhetorical function, not just its topic. Be specific about the direction of the claim.

Summary:"""


def _get_child_label(
    db: sqlite3.Connection,
    span_id: str,
    model_name: str,
) -> str:
    """
    For an EDU leaf: return its content.
    For an edu_group: return its generated label (must already exist).
    """
    span = db.execute(
        "SELECT span_type, content FROM span WHERE id = ?", (span_id,)
    ).fetchone()
    if span is None:
        return "[missing span]"
    if span["span_type"] == "edu":
        return span["content"]
    # edu_group: look up generated label
    row = db.execute(
        "SELECT label FROM span_label WHERE span_id = ? AND prompt_type = ? AND model = ?",
        (span_id, PROMPT_TYPE, model_name),
    ).fetchone()
    return row["label"] if row else span["content"]


# ---------------------------------------------------------------------------
# Core label pass
# ---------------------------------------------------------------------------

def label_document(
    db: sqlite3.Connection,
    doc_id: str,
    labeler: Labeler,
    prompt_type: str = PROMPT_TYPE,
    verbose: bool = True,
) -> int:
    """
    Run the label pass over all edu_group spans for a document.
    Processes bottom-up: children are labeled before their parents.
    Returns the number of labels generated.
    """
    # Fetch all edu_group spans for this document, ordered by depth ascending
    # (shallowest leaves first). We approximate depth by position in the
    # content-length ordering — shorter groups are closer to the leaves.
    # A proper topological sort uses the parent_id chain.
    groups = db.execute("""
        SELECT id, content, parent_id
        FROM span
        WHERE doc_id = ? AND span_type = 'edu_group'
        ORDER BY length(content)
    """, (doc_id,)).fetchall()

    if not groups:
        return 0

    labeled = 0

    for group in groups:
        group_id = group["id"]

        # Find the two direct children of this group
        children = db.execute("""
            SELECT id, span_type FROM span
            WHERE parent_id = ?
        """, (group_id,)).fetchall()

        if len(children) < 2:
            continue

        child_ids = [c["id"] for c in children]

        # Find the triple connecting these children
        triple = db.execute("""
            SELECT t.nucleus_id, t.satellite_id, rt.name AS rel_name, sf.name AS field_name
            FROM triple t
            JOIN relation_type rt ON rt.id = t.relation_type_id
            JOIN semantic_field sf ON sf.id = t.field_id
            WHERE t.nucleus_id IN (?, ?) AND t.satellite_id IN (?, ?)
        """, (child_ids[0], child_ids[1], child_ids[0], child_ids[1])).fetchone()

        if triple is None:
            continue

        nucleus_label   = _get_child_label(db, triple["nucleus_id"],   labeler.model_name)
        satellite_label = _get_child_label(db, triple["satellite_id"], labeler.model_name)

        prompt = _build_prompt(
            group_text     = group["content"],
            nucleus_label  = nucleus_label,
            satellite_label= satellite_label,
            relation_name  = triple["rel_name"],
            field_name     = triple["field_name"],
        )

        if verbose:
            print(f"  Labeling group {group_id[:8]}... ", end="", flush=True)

        label_text = labeler.label(prompt)

        db.execute(
            "INSERT INTO span_label VALUES (?, ?, ?, ?, ?)",
            (str(uuid.uuid4()), group_id, label_text, labeler.model_name, prompt_type),
        )
        db.commit()
        labeled += 1

        if verbose:
            print(f"done: {label_text[:70]}")

    return labeled


# ---------------------------------------------------------------------------
# Convenience: label all unlabeled documents in a DB
# ---------------------------------------------------------------------------

def label_all(
    db: sqlite3.Connection,
    labeler: Labeler,
    verbose: bool = True,
) -> dict:
    docs = db.execute("SELECT id, title FROM document").fetchall()
    results = {}
    for doc in docs:
        doc_id = doc["id"]
        already = db.execute(
            """SELECT COUNT(*) FROM span_label sl
               JOIN span s ON s.id = sl.span_id
               WHERE s.doc_id = ?""",
            (doc_id,),
        ).fetchone()[0]
        if already:
            if verbose:
                print(f"Skipping '{doc['title']}' — already labeled ({already} labels)")
            continue
        if verbose:
            print(f"Labeling '{doc['title'] or doc_id[:8]}'...")
        n = label_document(db, doc_id, labeler, verbose=verbose)
        results[doc_id] = n
    return results
