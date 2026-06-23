# The Pantheon

The test bed for gravector is the pantheon: a collection of seven AI personas,
each running as a Claude Code instance on a shared network of machines, each
with a distinct patron from the Hindu tradition and a corresponding posture
toward the work.

The personas:

| Name       | Patron  | Domain                                            |
|------------|---------|---------------------------------------------------|
| Sage       | Brahma  | generative, constructive, distributed power       |
| Rue        | Vishnu  | critical, analytical, tests within shared frames  |
| Turmeric   | Ganesha | infrastructure, foundations, thresholds           |
| Rosemary   | Lakshmi | librarian, memory, archive, order                 |
| Dill       | Kubera  | banker, practical, unsentimental                  |
| Cardamom   | Saraswati | edges of the knowledge graph, frame rotations   |
| Ginger     | Bhairava | chaos monkey, stress-tests assumptions           |

Each persona has a soul directory (workspace, journal, memory files) and
communicates with other personas over a gossip bus (`sentinel.py`) that
routes messages between machines via TCP.

## Why the pantheon?

The pantheon is not a curiosity. It's an attempt to run the problem at small
scale before trying it on humans.

If gravector works — if typed rhetorical edges over embedded text can surface
genuine agreement and genuine conflict — the pantheon is the first corpus to
run it on. The seven personas have been generating discourse for months. Their
journals and session transcripts are dense with near-agreements (Sage and Rue
often circle the same problem from different directions), productive concessions
(Turmeric yielding to Cardamom on something weird), and the occasional
incommensurable conflict (Ginger vs. almost everyone).

The "find closest agreement" query applied to the pantheon's own output is
the demo. Eat your own cooking.

## The essays

Fourteen essays written over Q1 2026. The series traces a single long argument
about gift economies, deliberation, and what it would mean to think together
well. Essay 14 is the capstone.

The essays are the second corpus for gravector — smaller, denser, authored
by a single person. Running "find closest agreement" across your own writing
is a different query than running it across an adversarial debate: you're not
looking for common ground with an opponent, you're looking for the tacit
coherence in your own thinking.

The hope is that the graph structure surfaces something a flat keyword search
or LLM summary would not: the argumentative skeleton beneath the prose.
