# gravector

An experiment in argument storage and comparison.

Take two pieces of text. Embed their claims clause by clause. Connect them
with typed rhetorical edges. Then ask: where do these arguments agree? Where
do they conflict? Show your work.

This is the software backing [Essay 14: Generative Agreement][essay14] —
the Q1 2026 capstone of a longer writing project on gift economies,
deliberation, and the question of what it would take to think together well.

[essay14]: https://substack.com/@triremerufus

---

## What's here

- **[docs/](docs/)** — the test bed: the pantheon of AI personas, the network
  of machines, and the lens sandbox that ties them together
- **[impl/](impl/)** — four whacks at a vector+graph store, with SQLite+RST
  going furthest; the query layer is the next thing to build
- **[req/](req/)** — requirements and test tracking
- **[requirements.txt](requirements.txt)** — Python dependencies

---

## The idea

Take a piece of text. Segment it into elementary discourse units (EDUs) —
roughly, clauses that make a single atomic claim. Embed each EDU as a vector.
Then connect pairs of EDUs with typed edges drawn from RST (Rhetorical
Structure Theory): *supports_claim*, *contradicts*, *elaborates*, *concedes*,
*qualifies*, and so on. The relation is a first-class entity — a triple that
can itself be embedded and compared.

Given two texts (an interview, a novel, an essay), the query is:

> Find the intersection of these arguments, and the ideas in apparent conflict.
> Compare and contrast. Show your work.

The show-your-work part is what makes this different from asking an LLM to
summarize both texts. The path from claim to claim is a traversal over a
typed graph — visible, auditable, correctable.

**Why not flat vector search?** "The earth is flat" and "the earth is not flat"
are near neighbors in embedding space. The edge type carries the argumentative
direction the vector cannot. Agreement is *near in embedding space AND
rhetorically compatible direction*. Conflict is *near AND pointing against*.

The test bed is [the pantheon](docs/pantheon.md) — fourteen essays by the
same author, which should be dense with near-agreements and the occasional
productive contradiction.

---

## Hardware

The implementation runs across three machines. See [docs/network.md](docs/network.md).

- **Obscura** — always-home server; SQLite DB lives here on `/mnt/spike`
- **Aperture** — DGX Spark; Gemma 4 31B via vllm for the RST label pass
- **Lens** — Raspberry Pi 5 running NixOS; the sandboxed opencode host that
  can reach both; see [docs/lens_access.md](docs/lens_access.md)

---

## Status

The ingest pipeline (Feng-Hirst → spans → triples → sqlite-vec) is built and
tested. The label pass (bottom-up Gemma summarization of argument structure)
is built. The MCP server for driving the pipeline from opencode is built.

The query layer — "find closest agreement" — is the next thing to build.

The git repo link will appear in a follow-up note on Essay 14 after some
polish on implementation and docs.
