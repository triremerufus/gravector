# Requirements

**Version:** 0.1  
**Status:** Draft

## Problem Statement

Given two pieces of prose (an interview, a novel, an essay), produce a
structured comparison that identifies: (a) where the arguments agree, and
(b) where they are in apparent conflict. Make the comparison auditable —
show the path from claim to claim, not just a summary.

Flat vector search is insufficient: semantically close sentences can argue
opposite things. The comparison needs both proximity in embedding space
and rhetorical direction encoded in edge types.

---

## Requirements

### GV-01: Clause-level Segmentation

The system shall segment input text into Elementary Discourse Units (EDUs)
using Feng-Hirst CRF parsing. EDUs are the leaf-level units of the argument
graph — roughly, clauses making a single atomic claim.

### GV-02: Clause Embedding

Each EDU shall be embedded as a dense vector using a sentence-level model
(default: `all-MiniLM-L6-v2`, 384 dimensions). The embedder shall be
pluggable (stub, local transformers, remote endpoint).

### GV-03: Typed Rhetorical Relations

RST relations between EDUs shall be stored as first-class entities (triples)
with typed, field-scoped predicates. Relation types are drawn from six
semantic fields: epistemic, causal, temporal, structural, social, evaluative.

A relation type's field is load-bearing: `supports_claim` in epistemic is
not the same predicate as `supports` in structural.

### GV-04: Triple Embedding

Triples shall themselves be embeddable — not just the spans they connect.
This enables vector search over argument structures, not just over text units.

### GV-05: Multi-level Hierarchy

The ingest pipeline shall build a hierarchical span tree:
- EDUs at the leaf level (atomic claims)
- `edu_group` spans at internal RST tree nodes
- Optionally: sentence, paragraph groupings above that

Each level of the hierarchy shall carry a generated rhetorical summary
(via bottom-up LLM label pass) so the argument structure can be read
at chapter/section/passage/EDU granularity.

### GV-06: Cross-document Triples

The system shall support triples connecting EDUs across documents.
Cross-document triples are how the "thicket" is formed from a corpus.

### GV-07: Find-Closest-Agreement Query

Given an input statement (or a span in the corpus), the system shall
return ranked candidates that:
1. Are near in embedding space (vector search over span embeddings)
2. Are rhetorically compatible — the RST lineage from candidate to its
   nucleus points in a supporting direction (not contradicting, not
   conceding against the direction of the query)

The query shall distinguish four outcomes:
- Near + compatible = agreement
- Near + opposing = conflict
- Near + neutral = elaboration (same territory, no argumentative relation)
- Far = no intersection found

### GV-08: MCP Server

The ingest pipeline shall be exposed as an MCP server (stdio protocol)
so that an LLM-driven agent on lens can call `ingest_text`, `label_document`,
`query_thicket`, and `show_hierarchy` without shell or broad filesystem access.

### GV-09: Portability

The primary implementation shall run entirely in-process with no server
dependency. A single SQLite file shall be the complete artifact of a run.
The system shall run on a laptop CPU without requiring a GPU.

---

## Out of Scope (v0.1)

- Real-time visualization (force-directed graph UI)
- Streaming ingest
- Multi-user / concurrent write access
- Embedding fine-tuning for rhetorical structure
