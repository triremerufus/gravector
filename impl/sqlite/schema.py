"""
RST thicket schema — graph-vector encoding layer.

Three levels of granularity, all embeddable:
  span         — a text unit (sentence, EDU, clause)
  triple       — a reified RST relation (nucleus, relation_type, satellite)
  triple_group — a named set of triples in a declared semantic field

Semantic fields prevent relation types from conflating meaning across domains.
A triple's field (via its relation_type) may differ from the group's declared
field — that mismatch is surfaced by the cross_field_triples view (the linter).

Embeddings are decoupled from spans: a span can have multiple embeddings,
each scoped to a model and optionally a semantic field. Most spans resolve
to one embedding in context; some are genuinely polysemous and hold two.
The tension between multiple embeddings on the same span is analytically
useful — it surfaces where argument clusters read the same text differently.
"""

import sqlite3
import sqlite_vec

EMBEDDING_DIM = 384  # all-MiniLM-L6-v2 or similar; change for local model


DDL = f"""
-- -----------------------------------------------------------------------
-- Semantic fields
-- The declared domain of discourse. Anchors what a relation type means.
-- Examples: epistemic, causal, temporal, social, structural, normative
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS semantic_field (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT
);

-- -----------------------------------------------------------------------
-- Relation types (belong to a field)
-- A relation type is always field-scoped — "supports" in epistemic is not
-- the same predicate as "supports" in structural, even if the word is shared.
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS relation_type (
    id           TEXT PRIMARY KEY,
    field_id     TEXT NOT NULL REFERENCES semantic_field(id),
    name         TEXT NOT NULL,
    is_symmetric INTEGER NOT NULL DEFAULT 0,
    is_transitive INTEGER NOT NULL DEFAULT 0,
    UNIQUE (field_id, name)
);

-- -----------------------------------------------------------------------
-- Source documents
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS document (
    id      TEXT PRIMARY KEY,
    title   TEXT,
    source  TEXT,
    content TEXT NOT NULL
);

-- -----------------------------------------------------------------------
-- Spans — text units, field-neutral
-- A span is just a slice of text. Its meaning in the graph is asserted
-- by the triples that connect it, not by the span itself.
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS span (
    id        TEXT PRIMARY KEY,
    doc_id    TEXT REFERENCES document(id),
    content   TEXT NOT NULL,
    span_type TEXT NOT NULL,  -- 'sentence' | 'edu' | 'clause' | 'paragraph'
    position  INTEGER,        -- ordinal within document
    parent_id TEXT REFERENCES span(id)  -- hierarchical nesting
);

-- -----------------------------------------------------------------------
-- Span embeddings — decoupled from span, multiple allowed per span
-- field_id: NULL means field-neutral (context already resolved the reading)
-- model: the embedding model that produced this vector
-- When a span has two embeddings, both are valid — the difference between
-- them is where different argument clusters diverge in their reading.
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS span_embedding (
    id       TEXT PRIMARY KEY,
    span_id  TEXT NOT NULL REFERENCES span(id),
    field_id TEXT REFERENCES semantic_field(id),
    model    TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS span_embedding_vec USING vec0(
    id        TEXT PRIMARY KEY,
    embedding float[{EMBEDDING_DIM}]
);

-- -----------------------------------------------------------------------
-- Triples — reified RST relations (first-class entities)
-- field_id is denormalized from relation_type for fast linter queries.
-- A triple can exist outside any group (ungrouped triples are valid).
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS triple (
    id               TEXT PRIMARY KEY,
    nucleus_id       TEXT NOT NULL REFERENCES span(id),
    satellite_id     TEXT NOT NULL REFERENCES span(id),
    relation_type_id TEXT NOT NULL REFERENCES relation_type(id),
    field_id         TEXT NOT NULL REFERENCES semantic_field(id),
    confidence       REAL,
    labeler          TEXT   -- 'feng-hirst' | 'gemma-26b' | 'manual'
);

CREATE TABLE IF NOT EXISTS triple_embedding (
    id       TEXT PRIMARY KEY,
    triple_id TEXT NOT NULL REFERENCES triple(id),
    field_id TEXT REFERENCES semantic_field(id),
    model    TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS triple_embedding_vec USING vec0(
    id        TEXT PRIMARY KEY,
    embedding float[{EMBEDDING_DIM}]
);

-- -----------------------------------------------------------------------
-- Triple groups — a named set of triples in a declared semantic field
-- Analogous to an RDF named graph: a bounded context for a set of
-- assertions. The declared field is the group's domain of discourse.
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS triple_group (
    id         TEXT PRIMARY KEY,
    field_id   TEXT NOT NULL REFERENCES semantic_field(id),
    label      TEXT,
    group_type TEXT   -- 'argument' | 'passage' | 'claim' | 'topic'
);

CREATE TABLE IF NOT EXISTS triple_group_embedding (
    id       TEXT PRIMARY KEY,
    group_id TEXT NOT NULL REFERENCES triple_group(id),
    field_id TEXT REFERENCES semantic_field(id),
    model    TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS triple_group_embedding_vec USING vec0(
    id        TEXT PRIMARY KEY,
    embedding float[{EMBEDDING_DIM}]
);

CREATE TABLE IF NOT EXISTS triple_group_member (
    group_id TEXT NOT NULL REFERENCES triple_group(id),
    triple_id TEXT NOT NULL REFERENCES triple(id),
    role      TEXT,  -- 'nucleus' | 'support' | 'qualifier' | 'concession' | 'contrast'
    PRIMARY KEY (group_id, triple_id)
);

-- -----------------------------------------------------------------------
-- Span labels — synthesized summaries of edu_group spans
-- Generated by a label pass (bottom-up LLM summarization).
-- Multiple labels per span allowed: different models or prompt strategies.
-- prompt_type distinguishes what the label is capturing.
-- -----------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS span_label (
    id          TEXT PRIMARY KEY,
    span_id     TEXT NOT NULL REFERENCES span(id),
    label       TEXT NOT NULL,
    model       TEXT NOT NULL,
    prompt_type TEXT NOT NULL  -- 'rhetorical_summary' | 'thesis' | 'topic'
);

-- -----------------------------------------------------------------------
-- Linter view: cross-field triples
-- Surfaces triples whose relation field differs from the group's declared
-- field. These are cross-domain utterances — not invalid, but notable.
-- Often where argumentative metaphor is doing load-bearing work.
-- -----------------------------------------------------------------------
CREATE VIEW IF NOT EXISTS cross_field_triples AS
SELECT
    tgm.group_id,
    tg.label          AS group_label,
    sf_g.name         AS group_field,
    tgm.triple_id,
    t.relation_type_id,
    rt.name           AS relation_name,
    sf_t.name         AS triple_field,
    tgm.role,
    t.labeler,
    t.confidence
FROM triple_group_member tgm
JOIN triple_group   tg   ON tg.id   = tgm.group_id
JOIN triple         t    ON t.id    = tgm.triple_id
JOIN relation_type  rt   ON rt.id   = t.relation_type_id
JOIN semantic_field sf_g ON sf_g.id = tg.field_id
JOIN semantic_field sf_t ON sf_t.id = t.field_id
WHERE t.field_id != tg.field_id;
"""


# -----------------------------------------------------------------------
# Seed data: initial semantic fields and relation types
# Minimal but not toy — enough to encode RST over argumentative prose.
# -----------------------------------------------------------------------

SEED_FIELDS = [
    ("epistemic",   "Belief, justification, evidence, inference — claims about what is known or warranted"),
    ("causal",      "Causation, enablement, prevention — how states and events produce other states and events"),
    ("temporal",    "Sequence, overlap, precedence — how events and states are ordered in time"),
    ("structural",  "Part-whole, elaboration, exemplification — how things are organized or composed"),
    ("social",      "Obligation, permission, request, commitment — claims about norms and social acts"),
    ("evaluative",  "Assessment, contrast, concession — judgements of quality, degree, or preference"),
]

SEED_RELATION_TYPES = [
    # epistemic
    ("epistemic", "supports_claim",   False, False),
    ("epistemic", "contradicts",      False, False),
    ("epistemic", "qualifies",        False, False),
    ("epistemic", "concedes",         False, False),
    ("epistemic", "grounds",          False, False),   # evidence for a belief
    ("epistemic", "infers",           False, True),    # A infers B (transitively)
    # causal
    ("causal",    "causes",           False, True),
    ("causal",    "enables",          False, False),
    ("causal",    "prevents",         False, False),
    ("causal",    "is_caused_by",     False, False),   # inverse; useful for linting direction errors
    # temporal
    ("temporal",  "precedes",         False, True),
    ("temporal",  "follows",          False, True),
    ("temporal",  "overlaps",         True,  False),
    ("temporal",  "contains",         False, False),
    # structural
    ("structural","elaborates",       False, False),
    ("structural","exemplifies",      False, False),
    ("structural","part_of",          False, True),
    ("structural","contrasts_with",   True,  False),
    # social
    ("social",    "requests",         False, False),
    ("social",    "commits_to",       False, False),
    ("social",    "permits",          False, False),
    ("social",    "prohibits",        False, False),
    # evaluative
    ("evaluative","prefers",          False, False),
    ("evaluative","concedes_value",   False, False),
    ("evaluative","contrasts_value",  True,  False),
]


def open_db(path: str = ":memory:") -> sqlite3.Connection:
    db = sqlite3.connect(path, check_same_thread=False)
    db.row_factory = sqlite3.Row
    db.enable_load_extension(True)
    sqlite_vec.load(db)
    db.enable_load_extension(False)
    db.executescript(DDL)
    _seed(db)
    db.commit()
    return db


def _seed(db: sqlite3.Connection) -> None:
    import uuid

    field_ids: dict[str, str] = {}
    for name, desc in SEED_FIELDS:
        existing = db.execute(
            "SELECT id FROM semantic_field WHERE name = ?", (name,)
        ).fetchone()
        if existing:
            field_ids[name] = existing["id"]
        else:
            fid = str(uuid.uuid4())
            db.execute(
                "INSERT INTO semantic_field VALUES (?, ?, ?)", (fid, name, desc)
            )
            field_ids[name] = fid

    for field_name, rel_name, symmetric, transitive in SEED_RELATION_TYPES:
        existing = db.execute(
            "SELECT id FROM relation_type WHERE field_id = ? AND name = ?",
            (field_ids[field_name], rel_name),
        ).fetchone()
        if not existing:
            db.execute(
                "INSERT INTO relation_type VALUES (?, ?, ?, ?, ?)",
                (str(uuid.uuid4()), field_ids[field_name], rel_name,
                 int(symmetric), int(transitive)),
            )
