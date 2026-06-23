# Neo4j Adapter

`conftest.py` contains `Neo4jAdapter` — an implementation of `MemoryInterface`
using the Neo4j Python driver against Neo4j 5.x.

Schema: `(:Persona {id, name})`, `(:Message {id, content, timestamp, embedding})`,
`(:Message)-[:SENT_BY]->(:Persona)`, `(:Message)-[:REPLY_TO]->(:Message)`.
Vector index `message_embedding` on `Message.embedding` (cosine, dim=4).

Test isolation is via UUID-namespaced node labels per session; ML-014
(persistence across restart) uses a dedicated label pair.

## To run

Start Neo4j via `docker-compose.yml` at the repo root, then:

```bash
pip install -r requirements.txt
NEO4J_PASS=pantheon pytest conftest.py
```

## Why we didn't go further

The Cypher graph model maps naturally to discourse structure. The vector
index is a first-class Neo4j feature. Community edition limits to one
database, which requires label-based isolation instead of database isolation
(slightly awkward). Ultimately: requires a running server, and the SQLite
path is more portable for the folkware use case.
