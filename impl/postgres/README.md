# Postgres + pgvector Adapter

`conftest.py` contains `PostgresAdapter` — an implementation of `MemoryInterface`
using psycopg2 against Postgres with the `pgvector` extension.

Per-run schema isolation: each test session creates a fresh schema (no TRUNCATE
needed). ML-014 uses a named persistent schema `ml014_persist` across two
separate pytest invocations.

## To run

Start Postgres via `docker-compose.yml` at the repo root (service: postgres),
then:

```bash
pip install -r requirements.txt
PG_DSN="host=localhost port=5432 dbname=pantheon user=pantheon password=pantheon" pytest conftest.py
```

## Why we didn't go further

The strongest SQL semantics of the four, and `pgvector` is well-maintained.
But it's the most infrastructure-heavy option: Postgres server, pgvector
extension, schema management. For a tool meant to be understood and handed on,
a file-based SQLite DB is a better starting point.
