#!/usr/bin/env python3
"""
Tests for the RST thicket pipeline.
Run: cd impl-rst && source ../.venv/bin/activate && python3 -m pytest test_thicket.py -v
"""

import json
import sqlite3
import sys
import uuid
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import schema as _schema
import ingest as _ingest
import label_pass as _label


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db():
    return _schema.open_db(":memory:")


@pytest.fixture
def populated_db(db):
    """DB with one document, two EDU spans, one edu_group, one triple."""
    doc_id = str(uuid.uuid4())
    db.execute("INSERT INTO document VALUES (?, ?, ?, ?)",
               (doc_id, "Test Doc", "", "The sky is blue. Clouds form from water."))

    edu1_id = str(uuid.uuid4())
    edu2_id = str(uuid.uuid4())
    group_id = str(uuid.uuid4())

    db.execute("INSERT INTO span VALUES (?, ?, ?, ?, ?, ?)",
               (group_id, doc_id, "The sky is blue. Clouds form from water.", "edu_group", None, None))
    db.execute("INSERT INTO span VALUES (?, ?, ?, ?, ?, ?)",
               (edu1_id, doc_id, "The sky is blue.", "edu", 0, group_id))
    db.execute("INSERT INTO span VALUES (?, ?, ?, ?, ?, ?)",
               (edu2_id, doc_id, "Clouds form from water.", "edu", 1, group_id))

    rel = db.execute(
        "SELECT rt.id, rt.field_id FROM relation_type rt "
        "JOIN semantic_field sf ON sf.id=rt.field_id "
        "WHERE sf.name='structural' AND rt.name='elaborates'"
    ).fetchone()

    triple_id = str(uuid.uuid4())
    db.execute("INSERT INTO triple VALUES (?, ?, ?, ?, ?, ?, ?)",
               (triple_id, edu1_id, edu2_id, rel["id"], rel["field_id"], 0.9, "manual"))
    db.commit()

    return db, doc_id, group_id, edu1_id, edu2_id


# ---------------------------------------------------------------------------
# Schema tests
# ---------------------------------------------------------------------------

def test_schema_opens():
    db = _schema.open_db(":memory:")
    tables = {r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    for t in ("span", "triple", "triple_group", "span_embedding",
              "span_label", "semantic_field", "relation_type"):
        assert t in tables, f"Missing table: {t}"


def test_schema_seed_data(db):
    fields = {r["name"] for r in db.execute("SELECT name FROM semantic_field").fetchall()}
    assert fields == {"epistemic", "causal", "temporal", "structural", "social", "evaluative"}
    rel_count = db.execute("SELECT COUNT(*) FROM relation_type").fetchone()[0]
    assert rel_count >= 20


def test_cross_field_view_exists(db):
    db.execute("SELECT * FROM cross_field_triples LIMIT 1").fetchall()


# ---------------------------------------------------------------------------
# Ingest tests
# ---------------------------------------------------------------------------

def test_stub_embedder_dim():
    e = _ingest.StubEmbedder()
    v = e.embed("hello world")
    assert len(v) == 384
    assert all(x == 0.0 for x in v)


def test_ingest_stores_document(db):
    text = "The sky is blue. Water is wet. Clouds bring rain."
    result = _ingest.ingest_document(db, text=text, embedder=_ingest.StubEmbedder(), title="test")
    assert "doc_id" in result
    doc = db.execute("SELECT id FROM document WHERE id=?", (result["doc_id"],)).fetchone()
    assert doc is not None


def test_ingest_embeddings_match_edus(db):
    text = "The fox jumps. The lazy dog sleeps. Rain falls on the plain."
    result = _ingest.ingest_document(db, text=text, embedder=_ingest.StubEmbedder())
    if result["edus"] > 0:
        emb_count = db.execute(
            "SELECT COUNT(*) FROM span_embedding se "
            "JOIN span s ON s.id=se.span_id WHERE s.doc_id=?",
            (result["doc_id"],)
        ).fetchone()[0]
        assert emb_count == result["embeddings"]


def test_ingest_triples_reference_real_spans(db):
    text = "The fox jumps. The lazy dog sleeps. Rain falls on the plain."
    result = _ingest.ingest_document(db, text=text, embedder=_ingest.StubEmbedder())
    if result["triples"] > 0:
        bad = db.execute(
            "SELECT COUNT(*) FROM triple t "
            "LEFT JOIN span n ON n.id=t.nucleus_id "
            "LEFT JOIN span s ON s.id=t.satellite_id "
            "WHERE n.id IS NULL OR s.id IS NULL"
        ).fetchone()[0]
        assert bad == 0, "Triple references nonexistent span"


# ---------------------------------------------------------------------------
# _dispatch tests
# ---------------------------------------------------------------------------

def _dispatch(name, args, in_memory_db):
    import mcp_server
    sentinel = ":test-mem:"
    mcp_server._dbs[sentinel] = in_memory_db
    return mcp_server._dispatch(name, dict(args, db_path=sentinel))


def test_dispatch_query_select(populated_db):
    db, doc_id, *_ = populated_db
    result = _dispatch("query_thicket", {"sql": "SELECT COUNT(*) as n FROM span"}, db)
    assert "rows" in result
    assert result["rows"][0]["n"] >= 3


def test_dispatch_query_rejects_writes(populated_db):
    db, *_ = populated_db
    with pytest.raises(ValueError, match="Only SELECT"):
        _dispatch("query_thicket", {"sql": "DROP TABLE span"}, db)


def test_dispatch_show_hierarchy_structure(populated_db):
    db, doc_id, group_id, edu1_id, edu2_id = populated_db
    result = _dispatch("show_hierarchy", {"doc_id": doc_id}, db)
    tree = result["tree"]
    assert tree is not None
    assert tree["span_type"] == "edu_group"
    assert len(tree["children"]) == 2
    assert {c["span_type"] for c in tree["children"]} == {"edu"}


def test_dispatch_show_hierarchy_missing_doc(populated_db):
    db, *_ = populated_db
    result = _dispatch("show_hierarchy", {"doc_id": "nonexistent"}, db)
    assert result["tree"] is None


def test_dispatch_query_result_json_serializable(populated_db):
    db, doc_id, *_ = populated_db
    result = _dispatch("query_thicket", {"sql": "SELECT * FROM document"}, db)
    json.dumps(result)  # must not raise


def test_dispatch_unknown_tool(populated_db):
    db, *_ = populated_db
    with pytest.raises(ValueError, match="Unknown tool"):
        _dispatch("nonexistent_tool", {}, db)


# ---------------------------------------------------------------------------
# Label pass tests
# ---------------------------------------------------------------------------

def test_stub_labeler_returns_string():
    lb = _label.StubLabeler()
    result = lb.label("any prompt")
    assert isinstance(result, str)
    assert len(result) > 0


def test_label_document_stub(populated_db):
    db, doc_id, *_ = populated_db
    n = _label.label_document(db, doc_id, _label.StubLabeler(), verbose=False)
    assert n == 1
    labels = db.execute(
        "SELECT sl.label FROM span_label sl "
        "JOIN span s ON s.id=sl.span_id WHERE s.doc_id=?",
        (doc_id,)
    ).fetchall()
    assert len(labels) == 1


def test_label_missing_doc_returns_zero(db):
    n = _label.label_document(db, "nonexistent", _label.StubLabeler(), verbose=False)
    assert n == 0


def test_label_stored_in_db(populated_db):
    db, doc_id, group_id, *_ = populated_db
    _label.label_document(db, doc_id, _label.StubLabeler(), verbose=False)
    row = db.execute(
        "SELECT label FROM span_label WHERE span_id=?", (group_id,)
    ).fetchone()
    assert row is not None
    assert row["label"] == "[stub label]"


# ---------------------------------------------------------------------------
# SSE endpoint smoke test
# ---------------------------------------------------------------------------

def test_sse_endpoint_responds():
    """Spin up the SSE server, verify /sse returns text/event-stream."""
    import asyncio
    import threading
    import time
    import urllib.request

    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.routing import Route, Mount
    import uvicorn
    import mcp_server

    TEST_PORT = 19777

    sse = SseServerTransport("/messages/")

    async def handle_sse(request):
        async with sse.connect_sse(request.scope, request.receive, request._send) as (r, w):
            await mcp_server.app.run(r, w, mcp_server.app.create_initialization_options())

    starlette_app = Starlette(routes=[
        Route("/sse", endpoint=handle_sse),
        Mount("/messages", app=sse.handle_post_message),
    ])
    config = uvicorn.Config(starlette_app, host="127.0.0.1", port=TEST_PORT, log_level="warning")
    server = uvicorn.Server(config)

    def run():
        asyncio.run(server.serve())

    t = threading.Thread(target=run, daemon=True)
    t.start()
    time.sleep(1.5)

    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{TEST_PORT}/sse",
            headers={"Accept": "text/event-stream"}
        )
        resp = urllib.request.urlopen(req, timeout=2)
        assert resp.status == 200
        ct = resp.headers.get("Content-Type", "")
        assert "text/event-stream" in ct
    except Exception as e:
        pytest.fail(f"/sse endpoint failed: {e}")
    finally:
        server.should_exit = True


def test_ingest_single_sentence_no_crash(db):
    """Single-sentence input: Feng-Hirst produces 1 EDU, walk() must not IndexError."""
    text = "Punjabi samosas are a healthy snack."
    result = _ingest.ingest_document(db, text=text, embedder=_ingest.StubEmbedder())
    assert "doc_id" in result
    # May produce 0 or 1 EDU depending on parser; must not raise
