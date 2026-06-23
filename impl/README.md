# Implementations

Four whacks at the same problem: a vector+graph store that can hold
discourse units, typed rhetorical relations, and support approximate
nearest-neighbor search across both.

The evaluation ran all four backends against a shared test suite covering
persona registration, message storage, thread retrieval, vector similarity
search, and persistence across restart. All four passed.

The choice to go further with SQLite was pragmatic: no container, no
server process, runs on a laptop, ships as a single file. For folkware,
the portability matters. The RST thicket schema built on top of SQLite
is in [sqlite/](sqlite/).

---

## Backends

### [helix/](helix/) — HelixDB

A graph-native database with built-in HNSW vector search. Queries are
written in a typed schema language (`.hx` files); the adapter calls
HelixDB's HTTP endpoints.

Interesting because the graph and vector layers are unified at the storage
level — you don't bolt a vector index onto a relational DB, the graph
traversal and the ANN search are the same operation. Less interesting
because it requires a running container and its query language is new
enough that debugging is slow.

### [neo4j/](neo4j/) — Neo4j 5.x

Cypher graph database with a native vector index on node properties.
The graph model maps cleanly to discourse structure (nodes are spans,
edges are relations). The vector index is a separate concern from
the graph traversal — you search by vector to find candidates, then
traverse the graph to recover argumentative direction.

Requires a running Neo4j instance. Community edition limits to one
database, which complicates isolation between test runs.

### [postgres/](postgres/) — Postgres + pgvector

The strongest SQL semantics of the four. `pgvector` adds vector
columns and an ANN index as a Postgres extension. Test isolation
via per-run schemas (no `TRUNCATE` needed).

Requires a running Postgres instance with the `pgvector` extension
installed. Overkill for a single-user local tool.

### [sqlite/](sqlite/) — SQLite + sqlite-vec

In-process, no container, no server. `sqlite-vec` adds HNSW-style
vector search as a virtual table (`vec0`). The full RST thicket schema
lives here: span embeddings, reified triples, triple groups, semantic
fields, the label pass, and the MCP server.

This is the one that went furthest down the road.
