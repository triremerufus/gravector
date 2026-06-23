"""
Pytest configuration for Postgres + pgvector implementation.

Requires a running Postgres instance with the pgvector extension.
Managed via docker-compose.yml (service: postgres).

Schema per test run is isolated via a unique schema name, so tests
never collide and no truncation is needed between runs.
ML-014 uses a persistent named schema across two pytest invocations.
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

import psycopg2
import psycopg2.extras
import pytest
from pgvector.psycopg2 import register_vector

sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.test_memory_layer import MemoryInterface, ML_SCALE

PG_DSN = os.environ.get(
    "PG_DSN", "host=localhost port=5432 dbname=pantheon user=pantheon password=pantheon"
)
ML014_STATE_FILE = Path("/tmp/ml014_postgres_state.json")
ML014_SCHEMA = "ml014_persist"

_TS = "2026-01-01T00:00:00Z"
_DIM = 4

_db_timing = {"total": 0.0, "count": 0}


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    c = _db_timing["count"]
    if c:
        total_ms = _db_timing["total"] * 1000
        avg_ms = total_ms / c
        terminalreporter.write_sep("-", "postgres db timing")
        terminalreporter.write_line(
            f"{c} calls, total={total_ms:.1f}ms, avg={avg_ms:.2f}ms/call"
        )


# ---------------------------------------------------------------------------
# Postgres adapter
# ---------------------------------------------------------------------------

class PostgresAdapter(MemoryInterface):
    """
    Postgres + pgvector implementation of MemoryInterface.

    Each instance owns one schema (default: a fresh UUID-named schema).
    Schema is created on construction and dropped on close() unless
    keep=True (used for ML-014 persistence check).

    Schema:
      persona(id UUID PK, name TEXT)
      message(id UUID PK, content TEXT, timestamp TEXT,
              persona_id UUID FK, parent_id UUID FK nullable)
      message_vec — pgvector column on message table
    """

    def __init__(self, schema: str = None, keep: bool = False):
        self.schema = schema or f"test_{uuid.uuid4().hex}"
        self.keep = keep
        self._conn = psycopg2.connect(PG_DSN)
        self._conn.autocommit = False
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._conn.commit()
        register_vector(self._conn)
        self._init_schema()

    def _init_schema(self):
        with self._conn.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {self.schema}")
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.schema}.persona (
                    id   UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    name TEXT NOT NULL
                )
            """)
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {self.schema}.message (
                    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    content    TEXT NOT NULL,
                    timestamp  TEXT NOT NULL,
                    persona_id UUID NOT NULL REFERENCES {self.schema}.persona(id),
                    parent_id  UUID REFERENCES {self.schema}.message(id),
                    embedding  vector({_DIM})
                )
            """)
            cur.execute(f"""
                CREATE INDEX IF NOT EXISTS message_embedding_idx
                ON {self.schema}.message
                USING hnsw (embedding vector_cosine_ops)
            """)
        self._conn.commit()

    def _execute(self, cur, *args, **kwargs):
        t0 = time.perf_counter()
        result = cur.execute(*args, **kwargs)
        _db_timing["total"] += time.perf_counter() - t0
        _db_timing["count"] += 1
        return result

    def _row(self, r) -> dict:
        return {"id": str(r[0]), "content": r[1], "timestamp": r[2]}

    # --- MemoryInterface ---

    def register_persona(self, name: str) -> str:
        with self._conn.cursor() as cur:
            self._execute(cur,
                f"INSERT INTO {self.schema}.persona (name) VALUES (%s) RETURNING id",
                (name,),
            )
            pid = cur.fetchone()[0]
        self._conn.commit()
        return str(pid)

    def store_message(
        self, content: str, embedding: list, timestamp: str, persona_id: str
    ) -> str:
        with self._conn.cursor() as cur:
            self._execute(cur,
                f"""INSERT INTO {self.schema}.message
                    (content, timestamp, persona_id, embedding)
                    VALUES (%s, %s, %s, %s) RETURNING id""",
                (content, timestamp, persona_id, embedding),
            )
            mid = cur.fetchone()[0]
        self._conn.commit()
        return str(mid)

    def store_reply(
        self,
        content: str,
        embedding: list,
        timestamp: str,
        persona_id: str,
        parent_id: str,
    ) -> str:
        with self._conn.cursor() as cur:
            self._execute(cur,
                f"""INSERT INTO {self.schema}.message
                    (content, timestamp, persona_id, parent_id, embedding)
                    VALUES (%s, %s, %s, %s, %s) RETURNING id""",
                (content, timestamp, persona_id, parent_id, embedding),
            )
            mid = cur.fetchone()[0]
        self._conn.commit()
        return str(mid)

    def get_messages_by_persona(self, persona_id: str) -> list:
        with self._conn.cursor() as cur:
            self._execute(cur,
                f"SELECT id, content, timestamp FROM {self.schema}.message WHERE persona_id = %s",
                (persona_id,),
            )
            return [self._row(r) for r in cur.fetchall()]

    def get_thread(self, message_id: str) -> list:
        with self._conn.cursor() as cur:
            self._execute(cur,
                f"SELECT id, content, timestamp FROM {self.schema}.message WHERE parent_id = %s",
                (message_id,),
            )
            return [self._row(r) for r in cur.fetchall()]

    def search_similar(self, embedding: list, k: int) -> list:
        with self._conn.cursor() as cur:
            self._execute(cur,
                f"""SELECT id, content, timestamp
                    FROM {self.schema}.message
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s""",
                (embedding, k),
            )
            return [self._row(r) for r in cur.fetchall()]

    def get_message_with_persona(self, message_id: str) -> dict:
        with self._conn.cursor() as cur:
            self._execute(cur,
                f"""SELECT m.id, m.content, m.timestamp, p.name
                    FROM {self.schema}.message m
                    JOIN {self.schema}.persona p ON p.id = m.persona_id
                    WHERE m.id = %s""",
                (message_id,),
            )
            r = cur.fetchone()
        return {"id": str(r[0]), "content": r[1], "timestamp": r[2], "persona_name": r[3]}

    def close(self):
        if not self.keep:
            with self._conn.cursor() as cur:
                cur.execute(f"DROP SCHEMA IF EXISTS {self.schema} CASCADE")
            self._conn.commit()
        self._conn.close()


# ---------------------------------------------------------------------------
# Session singleton — shared schema for all non-ML014 tests
# (UUID isolation, matching HelixDB's single-server model)
# ---------------------------------------------------------------------------

_SESSION_SCHEMA: str = f"session_{uuid.uuid4().hex}"
_session: PostgresAdapter | None = None


def _get_session() -> PostgresAdapter:
    global _session
    if _session is None:
        _session = PostgresAdapter(schema=_SESSION_SCHEMA, keep=True)
    return _session


def pytest_sessionfinish(session, exitstatus):
    global _session
    if _session is not None:
        with _session._conn.cursor() as cur:
            cur.execute(f"DROP SCHEMA IF EXISTS {_SESSION_SCHEMA} CASCADE")
        _session._conn.commit()
        _session._conn.close()
        _session = None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def memory(request):
    """
    Per-test adapter: reuses the session schema (UUID isolation).
    ML-014 passes use a persistent named schema instead.
    """
    if request.config.getoption("--ml014-write", default=False):
        adapter = PostgresAdapter(schema=ML014_SCHEMA, keep=True)
        yield adapter
        adapter.close()
    elif request.config.getoption("--ml014-check", default=False):
        adapter = PostgresAdapter(schema=ML014_SCHEMA, keep=True)
        yield adapter
        adapter.close()
    else:
        yield _get_session()


@pytest.fixture(scope="session")
def ml_bulk():
    """Session-scoped fixture for latency tests. Uses the shared session schema."""
    adapter = _get_session()
    run = uuid.uuid4().hex[:8]

    probe_pid = adapter.register_persona(f"LatencyProbe-{run}")
    heavy_pid = adapter.register_persona(f"LatencyHeavy-{run}")

    heavy_count = max(10, ML_SCALE // 10)
    total = ML_SCALE

    print(f"\n[ml_bulk] Inserting {total} messages into Postgres...")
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
        # Drop and recreate the persistent schema for a clean write
        with memory._conn.cursor() as cur:
            cur.execute(f"DROP SCHEMA IF EXISTS {ML014_SCHEMA} CASCADE")
            memory._conn.commit()
        memory._init_schema()
        pid = memory.register_persona(f"PersistenceTest-{uuid.uuid4().hex[:8]}")
        content = "persistence test message"
        mid = memory.store_message(content, [1.0, 0.0, 0.0, 0.0], _TS, pid)
        ML014_STATE_FILE.write_text(
            json.dumps({"persona_id": pid, "message_id": mid, "content": content})
        )
        print(f"\n[ml014] Wrote state to schema {ML014_SCHEMA}: pid={pid}, mid={mid}")
        return "write", pid, mid, content

    if check:
        if not ML014_STATE_FILE.exists():
            pytest.fail(f"--ml014-check requires {ML014_STATE_FILE} from a prior --ml014-write run")
        state = json.loads(ML014_STATE_FILE.read_text())
        return "check", state["persona_id"], state["message_id"], state["content"]

    return None


def pytest_addoption(parser):
    parser.addoption("--ml014-write", action="store_true", default=False,
                     help="ML-014 pass 1: write message to persistent schema")
    parser.addoption("--ml014-check", action="store_true", default=False,
                     help="ML-014 pass 2: verify message survived process restart")
