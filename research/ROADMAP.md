# Research roadmap

Research question: provenance-graph intrusion detectors such as FLASH flag malicious processes, but an analyst cannot see why, and nobody can see which training data shaped a decision. Training windows of real benchmarks can also contain label noise and attack activity inside supposedly benign data. Can training-data attribution, combined with subgraph explanations, make these detectors accountable, find contaminated or poisoned training data, and improve detection after cleaning, at a practical cost?

The program studies this on a synthetic provenance benchmark in which attacks, contamination, poisoning and label noise are planted with exact ground truth, which real datasets cannot provide, and ships a protocol for running the same pipeline on real data. **All results in this repository are measured on the synthetic benchmark. No experiment on DARPA TC, DARPA OpTC or Kellect data has been run.**

Status values: todo, in progress, done (with the pull request that finished the item).

| Milestone | Status |
|---|---|
| M1 Foundation | in progress |
| M2 Detector | todo |
| M3 Attribution methods | todo |
| M4 Attribution evaluation | todo |
| M5 Post-hoc explanations | todo |
| M6 Applications | todo |
| M7 Real-data readiness (never run here) | todo |
| M8 Paper and artifact | todo |

## M1 Foundation — in progress

- [x] `xpids` package and data model: nodes, events, graph snapshots and node tokens following the FLASH notebooks; exact ground-truth labels (attack chains, contamination, poisoning, label noise, benign noise).
- [x] Synthetic provenance benchmark generator: 13 benign program profiles, 4 multi-step attack templates, controllable benign-noise, contamination, poisoning and label-noise rates, deterministic per seed, small default sizes (about 400 training and 230 test nodes).
- [x] DARPA TC CDM JSON loader (CDM 18 and 20) ported from the notebooks' parser, tested on hand-made schema fixtures, with a writer so the synthetic benchmark runs through the same loader.
- [x] Result recording (`config.toml`, `metrics.json`, `env.json`) and a benchmark characterisation experiment.
- [x] `research/DATA.md`.
- [ ] Harder benchmark variant: today's characterisation shows that 80–90% of malicious test processes carry a token never seen in training, against 15–25% of benign ones, mostly because attack-created paths contain per-chain random tags. Add a setting in which attack artefacts reuse benign-looking names, so a vocabulary lookup no longer separates most attacks.
- [ ] Larger-scale preset (a few thousand nodes) for attribution-cost experiments.

## M2 Detector — todo

FLASH-style reimplementation following the notebooks (Word2Vec token embeddings with sinusoidal positional encoding, averaged per node, fed to a two-layer GraphSAGE node-type classifier; a node is anomalous when its predicted type disagrees with its true type), deterministic and trainable in about a minute on CPU on the default benchmark; at least one simpler baseline (for example a token-frequency or vocabulary-lookup detector); an evaluation harness with node-level precision, recall and F1, per-attack detection and false alarms.

## M3 Attribution methods — todo

Port the notebooks' leave-one-out retraining attribution (remove all training events of one executable, retrain, measure the change in the malicious processes' scores), generalised to leave-group-out; then gradient-based methods: TracIn, influence functions (conjugate gradient or LiSSA on the final layers), representer points and TRAK-style random projections. Attribute to graph-aware units (training processes and subgraphs), not only rows.

## M4 Attribution evaluation — todo

Linear datamodeling score and removal-and-retrain curves against exact leave-one-out on small synthetic instances; cost (wall time, memory) against fidelity.

## M5 Post-hoc explanations — todo

GNNExplainer as in the notebooks, PGExplainer, integrated gradients and saliency; fidelity+/−, sparsity, stability, and attack-path recall against the planted chains.

## M6 Applications — todo

(a) Finding attack-contaminated benign training data and measuring detection after cleaning; (b) detecting poisoned training samples; (c) joint explanation reports that pair the evidence subgraph with the responsible training data, later integrated with the threatpipe dashboard.

## M7 Real-data readiness (never run here) — todo

Harden the DARPA TC, OpTC and Kellect loaders on hand-made schema fixtures; write configs and a step-by-step guide so that someone with the data on a suitable machine can run M2–M6. This repository's automated runs never execute them.

## M8 Paper and artifact — todo

Grow the LaTeX draft in `paper/` from synthetic results, presented as a synthetic-benchmark study with a real-data protocol; one command per table and figure; a CI workflow for the fast tests; `CITATION.cff`; an artifact-evaluation style reproduction guide.
