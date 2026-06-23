# Test Tracking

Tests for the SQLite/RST implementation live in `impl/sqlite/test_thicket.py`.

## Status

| ID     | Description                                          | Status      |
|--------|------------------------------------------------------|-------------|
| GT-01  | Schema opens without error (in-memory)               | pass        |
| GT-02  | Seed data present after open (fields + relation types) | pass      |
| GT-03  | Document ingest with StubEmbedder                    | pass        |
| GT-04  | EDU spans created for each leaf node                 | pass        |
| GT-05  | edu_group spans created for each internal node       | pass        |
| GT-06  | Triple created for each internal node relation       | pass        |
| GT-07  | Span embeddings stored in vec0 virtual table         | pass        |
| GT-08  | StubEmbedder produces zero vectors (not null)        | pass        |
| GT-09  | Label pass runs with StubLabeler, stores span_label  | pass        |
| GT-10  | cross_field_triples view returns zero rows for seed data | pass    |
| GT-11  | Multiple embeddings per span allowed                 | pass        |
| GT-12  | Triple embedding stored and retrievable              | pass        |
| GT-13  | TransformersEmbedder produces non-zero, unit-normed vectors | skip (model not downloaded) |
| GT-14  | ApertureLabeler produces non-empty labels            | skip (Aperture not always available) |
| GV-07  | Find-closest-agreement query returns ranked candidates | not built  |
| GV-06  | Cross-document triple creation                       | not built  |

## Notes

GT-13 requires downloading `all-MiniLM-L6-v2` (~90 MB). Run once with network
access; subsequent runs use the HuggingFace cache.

GT-14 requires Aperture running Gemma 4 31B via vllm. Not part of the default
test run. Run with `pytest -m aperture` (marker not yet wired up).

GV-07 and GV-06 are the next things to build.
