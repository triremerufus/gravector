#!/usr/bin/env python3
"""
Thicket MCP server — exposes the RST ingest pipeline as structured tools.

Runs as a stdio MCP server (default) or SSE server (--sse --port N).
Stdio: opencode spawns this process directly.
SSE:   opencode connects to http://host:port/sse — useful when server
       runs on Obscura and opencode runs on lens.

Tools:
  ingest_text      — parse text into EDUs + triples, store in DB
  label_document   — bottom-up Gemma label pass over edu_group spans
  query_thicket    — read-only SQL query against the DB
  show_hierarchy   — labeled argument tree for a document
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

# Resolve paths relative to this file so it works wherever it's run from
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

import schema as _schema
import ingest as _ingest
import label_pass as _label

DEFAULT_DB = str(HERE / "thicket.db")


# ---------------------------------------------------------------------------
# Shared DB connection (lazy, per-path)
# ---------------------------------------------------------------------------

_dbs: dict[str, sqlite3.Connection] = {}

def _db(path: str | None = None) -> sqlite3.Connection:
    p = path or DEFAULT_DB
    if p not in _dbs:
        _dbs[p] = _schema.open_db(p)
    return _dbs[p]


# ---------------------------------------------------------------------------
# MCP server
# ---------------------------------------------------------------------------

app = Server("thicket")


@app.list_tools()
async def list_tools() -> list[Tool]:
    return [
        Tool(
            name="ingest_text",
            description=(
                "Parse a text document into EDUs (elementary discourse units), "
                "embed them, extract RST relations, and store the resulting graph "
                "in the thicket DB. Returns doc_id and counts."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "text":    {"type": "string", "description": "Document text to ingest"},
                    "title":   {"type": "string", "description": "Document title"},
                    "source":  {"type": "string", "description": "Source URL or path (optional)"},
                    "db_path": {"type": "string", "description": "DB path (optional, uses default)"},
                },
                "required": ["text"],
            },
        ),
        Tool(
            name="label_document",
            description=(
                "Run the bottom-up label pass over a document's edu_group spans. "
                "Calls Gemma 4 31B on Aperture to generate one-sentence rhetorical "
                "summaries at each level of the argument hierarchy. Run after ingest_text."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id":  {"type": "string", "description": "Document ID from ingest_text"},
                    "db_path": {"type": "string", "description": "DB path (optional)"},
                },
                "required": ["doc_id"],
            },
        ),
        Tool(
            name="query_thicket",
            description=(
                "Run a read-only SQL SELECT query against the thicket DB. "
                "Tables: document, span, span_embedding, triple, triple_group, "
                "triple_group_member, span_label, semantic_field, relation_type. "
                "View: cross_field_triples (linter)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "sql":     {"type": "string", "description": "SELECT query"},
                    "db_path": {"type": "string", "description": "DB path (optional)"},
                },
                "required": ["sql"],
            },
        ),
        Tool(
            name="show_hierarchy",
            description=(
                "Return the labeled argument hierarchy for a document as a nested tree. "
                "Each node has: id, content (truncated), span_type, label (if generated), "
                "and children. Root is the top-level edu_group; leaves are EDUs."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "doc_id":  {"type": "string", "description": "Document ID"},
                    "db_path": {"type": "string", "description": "DB path (optional)"},
                },
                "required": ["doc_id"],
            },
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: dict) -> list[TextContent]:
    try:
        result = _dispatch(name, arguments)
        return [TextContent(type="text", text=json.dumps(result, indent=2))]
    except Exception as e:
        import traceback
        return [TextContent(type="text", text=json.dumps({"error": str(e), "traceback": traceback.format_exc()}))]


def _dispatch(name: str, args: dict):
    db = _db(args.get("db_path"))

    if name == "ingest_text":
        embedder = _ingest.StubEmbedder()
        return _ingest.ingest_document(
            db,
            text=args["text"],
            embedder=embedder,
            title=args.get("title", ""),
            source=args.get("source", ""),
        )

    if name == "label_document":
        labeler = _label.ApertureLabeler()
        n = _label.label_document(db, args["doc_id"], labeler, verbose=False)
        return {"doc_id": args["doc_id"], "labeled": n}

    if name == "query_thicket":
        sql = args["sql"].strip()
        if not sql.upper().startswith("SELECT"):
            raise ValueError("Only SELECT queries are permitted")
        rows = db.execute(sql).fetchall()
        return {"rows": [dict(r) for r in rows]}

    if name == "show_hierarchy":
        return {"tree": _build_tree(db, args["doc_id"])}

    raise ValueError(f"Unknown tool: {name}")


def _build_tree(db: sqlite3.Connection, doc_id: str) -> dict | None:
    spans = db.execute("""
        SELECT s.id, s.content, s.span_type, s.parent_id,
               sl.label
        FROM span s
        LEFT JOIN span_label sl ON sl.span_id = s.id
        WHERE s.doc_id = ?
    """, (doc_id,)).fetchall()

    if not spans:
        return None

    by_id = {s["id"]: dict(s) for s in spans}
    children: dict[str | None, list] = {}
    for s in spans:
        parent = s["parent_id"]
        children.setdefault(parent, []).append(s["id"])

    roots = [sid for sid, s in by_id.items()
             if s["span_type"] == "edu_group"
             and (s["parent_id"] is None or s["parent_id"] not in by_id)]

    def node(sid: str) -> dict:
        s = by_id[sid]
        return {
            "id":        sid,
            "span_type": s["span_type"],
            "label":     s["label"],
            "content":   s["content"][:120] if s["content"] else None,
            "children":  [node(c) for c in children.get(sid, [])],
        }

    if not roots:
        return None
    return node(roots[0])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def _run_stdio():
    async with stdio_server() as (read, write):
        await app.run(read, write, app.create_initialization_options())


async def _run_sse(host: str, port: int):
    from mcp.server.sse import SseServerTransport
    from starlette.applications import Starlette
    from starlette.routing import Route, Mount
    import uvicorn

    sse = SseServerTransport("/messages/")

    async def handle_sse(request):
        async with sse.connect_sse(request.scope, request.receive, request._send) as (r, w):
            await app.run(r, w, app.create_initialization_options())

    starlette_app = Starlette(routes=[
        Route("/sse", endpoint=handle_sse),
        Mount("/messages", app=sse.handle_post_message),
    ])
    config = uvicorn.Config(starlette_app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    print(f"Thicket MCP server listening on {host}:{port}/sse", file=sys.stderr)
    await server.serve()


if __name__ == "__main__":
    import asyncio

    parser = argparse.ArgumentParser()
    parser.add_argument("--sse", action="store_true", help="Run as SSE server instead of stdio")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9777)
    args = parser.parse_args()

    if args.sse:
        asyncio.run(_run_sse(args.host, args.port))
    else:
        asyncio.run(_run_stdio())
