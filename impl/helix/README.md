# HelixDB Adapter

`conftest.py` contains `HelixAdapter` — an implementation of `MemoryInterface`
that calls HelixDB's HTTP API.

HelixDB is a graph-native database with HNSW vector search built in. Queries
are defined in a typed schema language (`.hx` files, in `helix-project/` at
the root of pantheon-eval). The adapter calls endpoints like `AddPersona`,
`AddMessage`, `SearchSimilar` via POST with JSON bodies.

All 17/17 memory layer tests passed. The `x-helix-duration-usec` header
provides server-side timing for each call.

## To run

Start the HelixDB container (see `docker-compose.yml` at the repo root),
then:

```bash
pip install -r requirements.txt
HELIX_URL=http://<container-ip>:6969 pytest conftest.py
```

## Why we didn't go further

The unified graph+vector model is genuinely interesting. The `.hx` schema
language is new enough that debugging schema changes is slow, and the
container IP changes on restart (requiring `docker inspect` to recover it).
For a single-user local tool, the operational overhead wasn't worth it.
