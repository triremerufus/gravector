"""
Pytest configuration for Neo4j implementation.

Uses the Neo4j Python driver against a Neo4j 5.x instance (docker-compose).
Vectors stored as node properties; vector index for ANN search.

Schema:
  (:Persona {id, name})
  (:Message {id, content, timestamp, embedding: float[]})
  (:Message)-[:SENT_BY]->(:Persona)
  (:Message)-[:REPLY_TO]->(:Message)

Vector index: 'message_embedding' on Message.embedding (cosine, dim=4)

Isolation: each test run uses a unique label prefix via a session UUID,
avoided by using a shared session driver (HelixDB-style, UUID isolation).
ML-014 uses a named database 'ml014' (Neo4j 5.x enterprise supports multiple
DBs, but community edition only has 'neo4j' and 'system'). We instead isolate
via a dedicated node label (:ML014Persona, :ML014Message) and clean up on write.
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

import pytest
from neo4j import GraphDatabase

sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.test_memory_layer import MemoryInterface, ML_SCALE

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASS = os.environ.get("NEO4J_PASS", "pantheon")
ML014_STATE_FILE = Path("/tmp/ml014_neo4j_state.json")

_TS = "2026-01-01T00:00:00Z"
_DIM = 4

_db_timing = {"total": 0.0, "count": 0}


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    c = _db_timing["count"]
    if c:
        total_ms = _db_timing["total"] * 1000
        avg_ms = total_ms / c
        terminalreporter.write_sep("-", "neo4j db timing")
        terminalreporter.write_line(
            f"{c} calls, total={total_ms:.1f}ms, avg={avg_ms:.2f}ms/call"
        )


# ---------------------------------------------------------------------------
# Neo4j adapter
# ---------------------------------------------------------------------------

class Neo4jAdapter(MemoryInterface):
    """
    Neo4j implementation of MemoryInterface.

    Uses generic Persona/Message labels. Isolation across concurrent runs
    is via UUID-namespaced names (same as HelixDB). For ML-014, a separate
    label prefix (ML014_) is used so data can be explicitly managed.
    """

    def __init__(self, driver, label_prefix: str = ""):
        self._driver = driver
        self._p = f"{label_prefix}Persona"
        self._m = f"{label_prefix}Message"
        self._prefix = label_prefix
        self._ensure_indexes()

    def _ensure_indexes(self):
        with self._driver.session() as s:
            # Uniqueness constraints (idempotent)
            s.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (p:{self._p}) REQUIRE p.id IS UNIQUE")
            s.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (m:{self._m}) REQUIRE m.id IS UNIQUE")
            # Vector index (idempotent in Neo4j 5.x)
            idx = f"{self._prefix}message_embedding"
            s.run(f"""
                CREATE VECTOR INDEX {idx} IF NOT EXISTS
                FOR (m:{self._m}) ON (m.embedding)
                OPTIONS {{indexConfig: {{
                    `vector.dimensions`: {_DIM},
                    `vector.similarity_function`: 'cosine'
                }}}}
            """)

    def _run(self, session, *args, **kwargs):
        t0 = time.perf_counter()
        result = session.run(*args, **kwargs)
        _db_timing["total"] += time.perf_counter() - t0
        _db_timing["count"] += 1
        return result

    def register_persona(self, name: str) -> str:
        pid = str(uuid.uuid4())
        with self._driver.session() as s:
            self._run(s, f"CREATE (:{self._p} {{id: $id, name: $name}})", id=pid, name=name)
        return pid

    def store_message(
        self, content: str, embedding: list, timestamp: str, persona_id: str
    ) -> str:
        mid = str(uuid.uuid4())
        with self._driver.session() as s:
            self._run(s, f"""
                MATCH (p:{self._p} {{id: $pid}})
                CREATE (m:{self._m} {{
                    id: $id, content: $content,
                    timestamp: $ts, embedding: $emb
                }})-[:SENT_BY]->(p)
            """, pid=persona_id, id=mid, content=content, ts=timestamp, emb=embedding)
        return mid

    def store_reply(
        self,
        content: str,
        embedding: list,
        timestamp: str,
        persona_id: str,
        parent_id: str,
    ) -> str:
        mid = str(uuid.uuid4())
        with self._driver.session() as s:
            self._run(s, f"""
                MATCH (p:{self._p} {{id: $pid}})
                MATCH (parent:{self._m} {{id: $parent_id}})
                CREATE (m:{self._m} {{
                    id: $id, content: $content,
                    timestamp: $ts, embedding: $emb
                }})-[:SENT_BY]->(p),
                (m)-[:REPLY_TO]->(parent)
            """, pid=persona_id, parent_id=parent_id,
                 id=mid, content=content, ts=timestamp, emb=embedding)
        return mid

    def get_messages_by_persona(self, persona_id: str) -> list:
        with self._driver.session() as s:
            result = self._run(s, f"""
                MATCH (m:{self._m})-[:SENT_BY]->(p:{self._p} {{id: $pid}})
                RETURN m.id AS id, m.content AS content, m.timestamp AS timestamp
            """, pid=persona_id)
            return [{"id": r["id"], "content": r["content"], "timestamp": r["timestamp"]}
                    for r in result]

    def get_thread(self, message_id: str) -> list:
        with self._driver.session() as s:
            result = self._run(s, f"""
                MATCH (m:{self._m})-[:REPLY_TO]->(parent:{self._m} {{id: $mid}})
                RETURN m.id AS id, m.content AS content, m.timestamp AS timestamp
            """, mid=message_id)
            return [{"id": r["id"], "content": r["content"], "timestamp": r["timestamp"]}
                    for r in result]

    def search_similar(self, embedding: list, k: int) -> list:
        idx = f"{self._prefix}message_embedding"
        with self._driver.session() as s:
            result = self._run(s, f"""
                CALL db.index.vector.queryNodes($idx, $k, $emb)
                YIELD node, score
                RETURN node.id AS id, node.content AS content, node.timestamp AS timestamp
            """, idx=idx, k=k, emb=embedding)
            return [{"id": r["id"], "content": r["content"], "timestamp": r["timestamp"]}
                    for r in result]

    def get_message_with_persona(self, message_id: str) -> dict:
        with self._driver.session() as s:
            result = self._run(s, f"""
                MATCH (m:{self._m} {{id: $mid}})-[:SENT_BY]->(p:{self._p})
                RETURN m.id AS id, m.content AS content,
                       m.timestamp AS timestamp, p.name AS persona_name
            """, mid=message_id)
            r = result.single()
        return {"id": r["id"], "content": r["content"],
                "timestamp": r["timestamp"], "persona_name": r["persona_name"]}

    def delete_all(self):
        """Remove all nodes with this adapter's labels."""
        with self._driver.session() as s:
            s.run(f"MATCH (m:{self._m}) DETACH DELETE m")
            s.run(f"MATCH (p:{self._p}) DETACH DELETE p")

    def close(self):
        pass  # driver is shared; closed at session teardown


# ---------------------------------------------------------------------------
# Session singleton
# ---------------------------------------------------------------------------

_driver = None
_session_adapter: Neo4jAdapter | None = None


def _get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASS))
    return _driver


def _get_session_adapter() -> Neo4jAdapter:
    global _session_adapter
    if _session_adapter is None:
        _session_adapter = Neo4jAdapter(_get_driver())
    return _session_adapter


def pytest_sessionfinish(session, exitstatus):
    global _driver, _session_adapter
    if _driver is not None:
        _driver.close()
        _driver = None
    _session_adapter = None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def memory(request):
    """
    Per-test adapter using the shared session driver (UUID isolation).
    ML-014 passes use a dedicated label prefix for explicit lifecycle control.
    """
    if request.config.getoption("--ml014-write", default=False):
        adapter = Neo4jAdapter(_get_driver(), label_prefix="ML014_")
        adapter.delete_all()   # clean slate for write pass
        yield adapter
        # Leave data in place for --ml014-check
    elif request.config.getoption("--ml014-check", default=False):
        adapter = Neo4jAdapter(_get_driver(), label_prefix="ML014_")
        yield adapter
        adapter.delete_all()   # clean up after check
    else:
        yield _get_session_adapter()


@pytest.fixture(scope="session")
def ml_bulk():
    """Session-scoped fixture for latency tests."""
    adapter = _get_session_adapter()
    run = uuid.uuid4().hex[:8]

    probe_pid = adapter.register_persona(f"LatencyProbe-{run}")
    heavy_pid = adapter.register_persona(f"LatencyHeavy-{run}")

    heavy_count = max(10, ML_SCALE // 10)
    total = ML_SCALE

    print(f"\n[ml_bulk] Inserting {total} messages into Neo4j...")
    for i in range(heavy_count):
        adapter.store_message(f"heavy-{i}", _cycle_emb(i), _TS, heavy_pid)
    for i in range(total - heavy_count):
        adapter.store_message(f"bulk-{i}", _cycle_emb(i), _TS, probe_pid)

    print(f"[ml_bulk] Done.")
    yield probe_pid, heavy_pid


def _cycle_emb(i: int) -> list:
    vecs = [
        [1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0],
        [0.7, 0.7, 0.0, 0.0], [0.0, 0.7, 0.7, 0.0],
        [0.0, 0.0, 0.7, 0.7], [0.7, 0.0, 0.0, 0.7],
    ]
    return vecs[i % len(vecs)]


@pytest.fixture
def ml014_state(request, memory):
    """Two-pass persistence fixture for ML-014."""
    write = request.config.getoption("--ml014-write", default=False)
    check = request.config.getoption("--ml014-check", default=False)

    if write:
        pid = memory.register_persona(f"PersistenceTest-{uuid.uuid4().hex[:8]}")
        content = "persistence test message"
        mid = memory.store_message(content, [1.0, 0.0, 0.0, 0.0], _TS, pid)
        ML014_STATE_FILE.write_text(
            json.dumps({"persona_id": pid, "message_id": mid, "content": content})
        )
        print(f"\n[ml014] Wrote state: pid={pid}, mid={mid}")
        return "write", pid, mid, content

    if check:
        if not ML014_STATE_FILE.exists():
            pytest.fail(f"--ml014-check requires {ML014_STATE_FILE} from a prior --ml014-write run")
        state = json.loads(ML014_STATE_FILE.read_text())
        return "check", state["persona_id"], state["message_id"], state["content"]

    return None


def pytest_addoption(parser):
    parser.addoption("--ml014-write", action="store_true", default=False,
                     help="ML-014 pass 1: write message to Neo4j")
    parser.addoption("--ml014-check", action="store_true", default=False,
                     help="ML-014 pass 2: verify message survived process restart")
