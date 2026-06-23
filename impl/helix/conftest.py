"""
Pytest configuration for HelixDB implementation.

Provides:
  - memory fixture: HelixAdapter instance
  - ml_bulk fixture: session-scoped bulk data for latency tests
  - ml014_state fixture: two-pass persistence test support
"""

import json
import os
import sys
import uuid
from pathlib import Path

import pytest
import requests

# Allow importing from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from tests.test_memory_layer import MemoryInterface, ML_SCALE

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Default points at the test container (started by run_tests.sh).
# Override with HELIX_URL env var if you need to target a different instance.
# Never point at the live dev instance — use run_tests.sh which manages a
# dedicated test environment with a wiped volume per run.
HELIX_URL = os.environ.get("HELIX_URL", "http://172.18.0.2:6969")
ML014_STATE_FILE = Path("/tmp/ml014_helix_state.json")

# Embedding dimension must match the deployed schema (4-dim toy vectors in v0.1)
_TS = "2026-01-01T00:00:00Z"

# Server-side timing accumulator (populated from x-helix-duration-usec headers)
_server_timing = {"total": 0, "count": 0}


def pytest_terminal_summary(terminalreporter, exitstatus, config):
    c = _server_timing["count"]
    if c:
        total_ms = _server_timing["total"] / 1000
        avg_ms = total_ms / c
        terminalreporter.write_sep("-", "helix server-side timing")
        terminalreporter.write_line(
            f"{c} calls, total={total_ms:.1f}ms, avg={avg_ms:.2f}ms/call"
        )


# ---------------------------------------------------------------------------
# HelixDB HTTP adapter
# ---------------------------------------------------------------------------

class HelixAdapter(MemoryInterface):
    """
    Calls HelixDB HTTP endpoints defined in helix-project/db/queries.hx.
    Each query maps to POST /<QueryName> with a JSON body.
    """

    def __init__(self, base_url: str):
        self.base = base_url.rstrip("/")
        self.session = requests.Session()

    def _post(self, endpoint: str, body: dict) -> dict:
        url = f"{self.base}/{endpoint}"
        resp = self.session.post(url, json=body, timeout=15)
        resp.raise_for_status()
        usec = resp.headers.get("x-helix-duration-usec")
        if usec:
            _server_timing["total"] += int(usec)
            _server_timing["count"] += 1
        return resp.json()

    def register_persona(self, name: str) -> str:
        data = self._post("AddPersona", {"name": name})
        return data["p"]["id"]

    def store_message(
        self, content: str, embedding: list, timestamp: str, persona_id: str
    ) -> str:
        data = self._post(
            "AddMessage",
            {
                "content": content,
                "embedding": embedding,
                "timestamp": timestamp,
                "persona_id": persona_id,
            },
        )
        return data["m"]["id"]

    def store_reply(
        self,
        content: str,
        embedding: list,
        timestamp: str,
        persona_id: str,
        parent_id: str,
    ) -> str:
        data = self._post(
            "AddReply",
            {
                "content": content,
                "embedding": embedding,
                "timestamp": timestamp,
                "persona_id": persona_id,
                "parent_id": parent_id,
            },
        )
        return data["m"]["id"]

    def get_messages_by_persona(self, persona_id: str) -> list:
        data = self._post("GetMessagesByPersona", {"persona_id": persona_id})
        msgs = data.get("msgs") or []
        return [_norm(m) for m in msgs]

    def get_thread(self, message_id: str) -> list:
        data = self._post("GetThread", {"message_id": message_id})
        thread = data.get("thread") or []
        return [_norm(m) for m in thread]

    def search_similar(self, embedding: list, k: int) -> list:
        data = self._post("SearchSimilar", {"embedding": embedding, "k": k})
        results = data.get("results") or []
        return [_norm(m) for m in results]

    def get_message_with_persona(self, message_id: str) -> dict:
        data = self._post("GetMessageWithPersona", {"message_id": message_id})
        m = _norm(data["m"])
        # HelixDB returns edge traversals as lists even for single-valued edges
        p_raw = data["p"]
        p = p_raw[0] if isinstance(p_raw, list) else p_raw
        return {
            "id": m["id"],
            "content": m["content"],
            "timestamp": m["timestamp"],
            "persona_name": p.get("Name", p.get("name", "")),
        }


def _norm(node: dict) -> dict:
    """Normalize HelixDB node to lowercase-keyed dict.

    HelixDB returns schema field names as defined (Title-cased: Content, Timestamp).
    The 'id' field is always lowercase.
    """
    return {
        "id": node.get("id", ""),
        "content": node.get("Content", node.get("content", "")),
        "timestamp": node.get("Timestamp", node.get("timestamp", "")),
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def memory():
    """Per-test HelixDB adapter. No reset available; tests use UUID-namespaced names."""
    return HelixAdapter(HELIX_URL)


@pytest.fixture(scope="session")
def ml_bulk():
    """
    Session-scoped fixture that populates the store with ML_SCALE messages
    for latency tests (ML-015, ML-016, ML-017).

    Returns (probe_pid, heavy_pid):
      - probe_pid: persona with a small number of messages (write latency baseline)
      - heavy_pid: persona with ML_SCALE // 10 messages (traversal latency target)

    Note: HelixDB has no truncate endpoint, so data accumulates across sessions.
    The fixture always inserts fresh data tagged with a session UUID.
    """
    adapter = HelixAdapter(HELIX_URL)
    run = uuid.uuid4().hex[:8]

    probe_pid = adapter.register_persona(f"LatencyProbe-{run}")
    heavy_pid = adapter.register_persona(f"LatencyHeavy-{run}")

    heavy_count = max(10, ML_SCALE // 10)
    total = ML_SCALE

    print(
        f"\n[ml_bulk] Inserting {total} messages "
        f"({heavy_count} for heavy persona, {total - heavy_count} for probe)..."
    )

    # Bulk insert: heavy persona gets heavy_count messages
    for i in range(heavy_count):
        emb = _cycle_emb(i)
        adapter.store_message(f"heavy-{i}", emb, _TS, heavy_pid)

    # Remaining messages go to probe persona
    for i in range(total - heavy_count):
        emb = _cycle_emb(i)
        adapter.store_message(f"bulk-{i}", emb, _TS, probe_pid)

    print(f"[ml_bulk] Done. probe_pid={probe_pid}, heavy_pid={heavy_pid}")
    return probe_pid, heavy_pid


def _cycle_emb(i: int) -> list:
    """Cycle through unit vectors to spread HNSW graph distribution."""
    vecs = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.7, 0.7, 0.0, 0.0],
        [0.0, 0.7, 0.7, 0.0],
        [0.0, 0.0, 0.7, 0.7],
        [0.7, 0.0, 0.0, 0.7],
    ]
    return vecs[i % len(vecs)]


@pytest.fixture
def ml014_state(request, memory):
    """
    Two-pass fixture for ML-014 (persistence across restart).

    Usage:
      pytest --ml014-write   : stores a message, saves IDs to /tmp/ml014_helix_state.json
      pytest --ml014-check   : loads saved IDs, returns them for the test to verify
      (neither)              : returns None (test will skip)
    """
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
            pytest.fail(
                f"--ml014-check requires {ML014_STATE_FILE} from a prior --ml014-write run"
            )
        state = json.loads(ML014_STATE_FILE.read_text())
        return "check", state["persona_id"], state["message_id"], state["content"]

    return None


def pytest_addoption(parser):
    parser.addoption(
        "--ml014-write",
        action="store_true",
        default=False,
        help="ML-014 pass 1: store a message before restarting the container",
    )
    parser.addoption(
        "--ml014-check",
        action="store_true",
        default=False,
        help="ML-014 pass 2: verify the message survived the restart",
    )
