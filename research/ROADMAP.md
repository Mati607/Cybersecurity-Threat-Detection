# Research roadmap

Research question: provenance-graph intrusion detectors such as FLASH flag malicious processes, but an analyst cannot see why, and nobody can see which training data shaped a decision. Training windows of real benchmarks can also contain label noise and attack activity inside supposedly benign data. Can training-data attribution, combined with subgraph explanations, make these detectors accountable, find contaminated or poisoned training data, and improve detection after cleaning, at a practical cost?

The program studies this on a synthetic provenance benchmark in which attacks, contamination, poisoning and label noise are planted with exact ground truth, which real datasets cannot provide, and ships a protocol for running the same pipeline on real data. **All results in this repository are measured on the synthetic benchmark. No experiment on DARPA TC, DARPA OpTC or Kellect data has been run.**

Status values: todo, in progress, done (with the pull request that finished the item).

| Milestone | Status |
|---|---|
| M1 Foundation | in progress |
| M2 Detector | done (#3; one follow-up item open) |
| M3 Attribution methods | in progress |
| M4 Attribution evaluation | in progress |
| M5 Post-hoc explanations | todo |
| M6 Applications | in progress |
| M7 Real-data readiness (never run here) | todo |
| M8 Paper and artifact | todo |

## M1 Foundation — in progress

- [x] `xpids` package and data model: nodes, events, graph snapshots and node tokens following the FLASH notebooks; exact ground-truth labels (attack chains, contamination, poisoning, label noise, benign noise).
- [x] Synthetic provenance benchmark generator: 13 benign program profiles, 4 multi-step attack templates, controllable benign-noise, contamination, poisoning and label-noise rates, deterministic per seed, small default sizes (about 400 training and 230 test nodes).
- [x] DARPA TC CDM JSON loader (CDM 18 and 20) ported from the notebooks' parser, tested on hand-made schema fixtures, with a writer so the synthetic benchmark runs through the same loader.
- [x] Result recording (`config.toml`, `metrics.json`, `env.json`) and a benchmark characterisation experiment.
- [x] `research/DATA.md`.
- [x] Harder benchmark variants (2026-12-08): `Camouflage` levels `names` (benign-looking paths and executable names) and `full` (also benign network peers). Measured effect: the unseen-executable fraction of malicious test processes falls from 0.40 to 0.10, and vocabulary-baseline recall from 0.72 to 0.42 under `full`, but ROC AUC stays 0.87 because attack processes still touch sensitive files and rare actions that benign training processes never touch (see the lab notebook).
- [ ] Sensitive-file variant: benign programs occasionally read or write the same sensitive files and perform the same rare actions as attacks, so that token identity alone no longer separates attacks and a detector needs program and order context.
- [ ] Larger-scale preset (a few thousand nodes) for attribution-cost experiments.

## M2 Detector — done except one follow-up

- [x] Detector interface (`xpids/detectors/`) and three token baselines: vocabulary lookup, per-type token rarity, and FLASH's type-disagreement rule with a naive Bayes classifier (2026-12-08).
- [x] Evaluation harness (`xpids/evaluation.py`): node- and process-level ROC AUC and average precision, process precision, recall, F1 and false alarms at a threshold calibrated on out-of-fold training scores only, per-chain and per-template detection (2026-12-08).
- [x] Baseline experiment on tagged, camouflaged and corrupted benchmarks, 5 seeds (`research/results/2026-12-08-baseline-detectors/`).
- [x] FLASH-style graph detector (2026-12-11): numpy skip-gram token embeddings with sinusoidal positional encoding (`xpids/embeddings.py`) and a two-layer GraphSAGE node-type classifier with hand-derived, finite-difference-checked gradients (`xpids/sage.py`), following the notebooks' architecture and training settings; type-disagreement rule plus a `1 - P(true type)` score (`xpids/detectors/flash.py`). Evaluated with the same harness and settings, 5 seeds (`research/results/2026-12-11-flash-detector/`): it ranks malicious processes below the token baselines (process ROC AUC 0.69–0.72 against 0.77–0.92), but its ranking is nearly unchanged by contamination and poisoning, its threshold-free rule has a benign false-alarm rate of at most 0.005, and it catches a different set of attack templates. A symmetric-edge ablation is worse in every setting.
- [x] Final-layer ablation switch `normalize_output` (2026-12-16). On the corrupted full-camouflage benchmark the convex final layer (no normalisation, single softmax) reaches process ROC AUC 0.609 ± 0.012 against 0.591 ± 0.056 for the notebooks' layer, 3 seeds.
- [ ] Close the gap to the notebooks' training budget (Word2Vec for 300 epochs) once a cheaper embedding schedule is measured, and test whether the detector's ranking depends on it.

Scope: FLASH-style reimplementation following the notebooks (Word2Vec token embeddings with sinusoidal positional encoding, averaged per node, fed to a two-layer GraphSAGE node-type classifier; a node is anomalous when its predicted type disagrees with its true type), deterministic and trainable in about a minute on CPU on the default benchmark; at least one simpler baseline (for example a token-frequency or vocabulary-lookup detector); an evaluation harness with node-level precision, recall and F1, per-attack detection and false alarms.

## M3 Attribution methods — in progress

- [x] Removal units (`xpids/attribution/units.py`): executables as in the notebooks, single processes, and process trees (a root process with every process it forked) (2026-12-12).
- [x] Leave-group-out retraining attribution (`xpids/attribution/loo.py`), ported from the notebooks' leave-one-out loop and generalised to any unit, with a retraining-noise floor, and ranking-quality metrics against the planted corruption (`xpids/attribution/quality.py`) (2026-12-12).
- [x] Experiment: attribution of planted test attacks to training units, 3 detectors, 3 unit kinds, 3 seeds (`research/results/2026-12-12-leave-group-out-attribution/`). For token rarity, attribution ranks corrupted process trees first (AP 0.942 ± 0.028 against chance 0.091, and against 0.447 ± 0.210 for ranking units by their own held-out anomaly score). For the FLASH-style detector it is above chance but below that reference (AP 0.270 ± 0.135 against 0.435 ± 0.030), much of its signal is within retraining noise, and poisoning is not found by either ranking.
- [x] Seed-averaged leave-group-out (`seed_averaged_leave_group_out`) with per-unit standard errors, and frozen-embedding refits of the FLASH-style detector (`FrozenEmbeddingFlash`) that retrain only the classifier (2026-12-14). Measured: with three classifier seeds, about 12% of units are resolved beyond two standard errors.
- [x] TracIn on the GraphSAGE classifier (`xpids/attribution/tracin.py`): checkpoint replay with plain and Adam-scaled inner products, and a final-checkpoint variant (2026-12-14). Experiment `research/results/2026-12-14-tracin-attribution/`: against the 3-seed frozen-embedding reference, process-tree Pearson 0.464 ± 0.143 but Spearman 0.121 ± 0.092; contaminated-tree AP 0.944 ± 0.096 for Adam-scaled TracIn, the same as the 3-seed reference, at about 1 s instead of 23 s per seed; poisoning is still not found.
- [x] Influence functions and representer points on the classifier's final layer (`xpids/attribution/influence.py`), with direct, conjugate-gradient and Neumann-series (LiSSA-style) solvers (`xpids/attribution/solvers.py`) (2026-12-15). Experiment `research/results/2026-12-15-influence-attribution/`: a negative result. Against the 3-seed frozen-embedding reference, the best influence variant reaches process-tree Pearson 0.267 ± 0.186 and contaminated-tree AP 0.635 ± 0.434, against 0.469 ± 0.135 and 0.944 ± 0.096 for Adam-scaled TracIn. The final-layer Hessian is indefinite on every seed and the stationarity gap is 42.4 ± 13.4, so the assumptions of both methods do not hold for a classifier trained for 100 Adam epochs with dropout.
- [x] Stationary final layers and an exact final-layer re-optimisation reference (`xpids/attribution/reoptimise.py`), with a convex final-layer ablation (`SageConfig.normalize_output=False`, single softmax) (2026-12-16). Finding: the notebooks' L2-normalised final layer is scale invariant, so its weight-decay objective has no non-zero stationary point (gap at least 1 for every parameter value) and on the synthetic benchmark Newton descent on the unregularised loss does not converge but drives node outputs towards the normalisation singularity. On the convex ablation at its stationary point, influence functions reproduce the exact final-layer reference with process-tree Pearson 0.992 ± 0.005 (Newton step 0.997 ± 0.003), but that reference itself agrees with 3-seed full-classifier retraining only at 0.476 ± 0.079 and finds contaminated trees with AP 0.475 ± 0.098 against 0.944 ± 0.096 (`research/results/2026-12-16-final-layer-reference/`). The second-order approximation is not the bottleneck; the final-layer restriction is.
- [x] Influence over every classifier parameter (`xpids/attribution/whole_classifier.py`): central-difference Hessian and Gauss-Newton curvature, unit gradients corrected for mean re-weighting, an exact whole-classifier leave-group-out reference (loss-term or graph removal) with a fixed-metric optimiser, and first-layer scale diagnostics; hidden-layer normalisation and softplus switches in `SageConfig` (2026-12-17). Finding: the notebooks' first layer is L2-normalised too, so the whole classifier's weight-decayed objective has no stationary point (first-layer gap 36.9 ± 4.9), and the exact whole-classifier reference was checked only on a small smooth instance. Experiment `research/results/2026-12-17-whole-classifier-influence/`, convex final-layer ablation, against 3-seed frozen retraining: Gauss-Newton influence reaches process-tree Pearson 0.724 ± 0.152 (final-layer influence 0.664 ± 0.180, Adam-scaled TracIn 0.565 ± 0.099), higher than final-layer influence on every seed, and ranks contaminated trees first on every seed (AP 1.000); on single processes it is below final-layer influence by Pearson (0.531 ± 0.037 against 0.602 ± 0.126). The shifted exact Hessian is the weakest estimate (0.233 ± 0.288).
- [ ] An exact whole-classifier reference at benchmark scale, which needs a variant with a stationary point (no first-layer normalisation, smooth activation) and a faster route to it than descent from the Adam-trained parameters.
- [x] TRAK-style random projections (`xpids/attribution/trak.py`, margin gradients in `xpids/attribution/margins.py`): Gaussian projections per ensemble member, the `1 - p` re-weighting, uniform or Fisher-weighted Gram matrix, ensembles of frozen-embedding refits (2026-12-19). Experiment `research/results/2026-12-19-trak-attribution/`: at the setting fixed before the run (k = 64, 5 models) LDS 0.398 ± 0.038 at 50% kept, below the 3-seed leave-group-out reference (0.531 ± 0.067) and Gauss-Newton influence (0.525 ± 0.067) on every seed, at about 0.013 s per unit; contaminated trees ranked first on every seed. Ensembling raises LDS on every seed for k up to 128, projected estimates score above the unprojected one, and stronger damping scored higher (0.504 ± 0.042 at 1e-1), but that trend was seen on the evaluation subsets and still has to be chosen on separate ones.

Scope: port the notebooks' leave-one-out retraining attribution (remove all training events of one executable, retrain, measure the change in the malicious processes' scores), generalised to leave-group-out; then gradient-based methods: TracIn, influence functions, representer points and TRAK-style random projections. Attribute to graph-aware units (training processes and subgraphs), not only rows.

## M4 Attribution evaluation — in progress

- [x] Agreement metrics between an estimate and an exact reference (`xpids/attribution/agreement.py`) and a first fidelity-against-cost comparison of TracIn with single-seed and seed-averaged leave-group-out (2026-12-14).
- [x] Fidelity against cost for influence functions and representer points on the same reference, and solver accuracy (conjugate gradient within 3e-9 of the direct solve; the Neumann series still has a relative error of 3.5e-3 after 1000 terms at damping 1e-2) (2026-12-15).
- [x] Approximation error separated from model restriction (2026-12-16): influence against an exact final-layer re-optimisation, and that re-optimisation against full retraining; damping from 0 to 1e-2.
- [x] Whole-classifier influence, final-layer influence and TracIn on one reference and one detector, with cost per unit (Gauss-Newton influence about 0.01 s per unit against 0.36 s for the reference) (2026-12-17).
- [ ] Agreement as a function of the number of reference seeds and of the TracIn checkpoint interval.
- [x] TRAK placed on the same held-out subsets as the 2026-12-18 estimates, which it reproduces exactly; grid over projection dimension and ensemble size with cost per unit (2026-12-19).
- [x] Hyper-parameters of the cheap estimates chosen on the datamodel-fitting subsets and scored on the held-out ones (`xpids/attribution/selection.py`, 2026-12-21). Experiment `research/results/2026-12-21-hyperparameter-selection/`, 60 fitting and 40 held-out subsets per kept fraction, grids and criterion fixed beforehand: TRAK chosen per seed reaches held-out LDS 0.518 ± 0.019 at 50% kept, against 0.398 ± 0.038 for the 2026-12-19 setting (higher on every seed; every choice uses 5 models and damping 1e-1 or 1), next to the reference 0.531 ± 0.067 and chosen Gauss-Newton influence 0.534 ± 0.052 (per seed: above the reference on two of three, above Gauss-Newton on one); at 90% kept it stays below the reference on every seed. The exact TRAK setting is unstable under bootstrap resampling (chosen in 44% to 92.5% of resamples) but the regret is 0.010 ± 0.009. Selection keeps the earlier Gauss-Newton and final-layer dampings on most seeds; for the Hessian it moves to stronger damping and raises LDS, but then misses the contaminated trees on two seeds.
- [x] Linear datamodeling score over random subsets, linear datamodels, and removal-and-retrain curves (`xpids/attribution/datamodels.py`, `xpids/attribution/removal.py`) (2026-12-18). Experiment `research/results/2026-12-18-datamodeling-score/`, process trees, 40 held-out subsets keeping 50% of the trees: a linear datamodel fitted on 60 other subsets reaches LDS 0.612 ± 0.022 (higher than the 3-seed leave-group-out reference on two seeds of three, at a similar refit cost), the reference 0.531 ± 0.067, Gauss-Newton influence at damping 1e-2 0.525 ± 0.067 (above damping 0 on every seed), final-layer influence 0.511 ± 0.084, Adam-scaled TracIn 0.429 ± 0.059; one seed's refits predict another's at 0.743 ± 0.043. Keeping 90% lowers every LDS. Removing a ranking's top 4 trees raises the malicious targets' mean score by 0.20 to 0.25 for every attribution ranking, against 0.17 for removing the planted contamination first and about 0 for random removal, so benign trees also mask the camouflaged attacks; detection after cleaning is left to M6.

Scope: linear datamodeling score and removal-and-retrain curves against exact leave-one-out on small synthetic instances; cost (wall time, memory) against fidelity.

## M5 Post-hoc explanations — todo

GNNExplainer as in the notebooks, PGExplainer, integrated gradients and saliency; fidelity+/−, sparsity, stability, and attack-path recall against the planted chains.

## M6 Applications — in progress

- [x] Cleaning the training window with attribution rankings and measuring detection on a held-out window (`xpids/cleaning.py`, `xpids/paired.py`, 2026-12-22). Experiment `research/results/2026-12-22-training-window-cleaning/`, 6 new benchmark seeds, hyper-parameters and budgets fixed beforehand: removing 4 process trees raises held-out average precision (0.437 to between 0.516 and 0.555) and chain detection (0.042 to between 0.625 and 0.667) on every seed for every attribution ranking, with a higher mean false-alarm rate (0.033 to between 0.052 and 0.070), but does not reliably raise ROC AUC, the pre-declared primary metric, and is not separated from ranking trees by their own held-out anomaly score, which needs no known attack. Follow-up `research/results/2026-12-22-cleaning-threshold-effect/`: most of the detection gain comes from the refitted detector, not from its recalibrated threshold.
- [ ] The small-budget comparison on fresh seeds with average precision and chain detection declared as primary: with 2 trees removed Gauss-Newton influence removed exactly the contamination on every seed, self-anomaly 1.17 of 2 trees.
- [ ] A stopping rule for the cleaning budget that uses the training window only; removing 8 trees raises false alarms without improving the ranking.
- [ ] Transfer of cleaning to attack templates absent from the incident, measured by detection (ROC AUC did not respond to cleaning), and the fall in `credential_harvest` ranking quality after cleaning.
- [ ] Detecting poisoned training samples; no ranking tried so far finds them.
- [ ] Joint explanation reports that pair the evidence subgraph with the responsible training data (needs M5), later integrated with the threatpipe dashboard.

Scope: (a) finding attack-contaminated benign training data and measuring detection after cleaning; (b) detecting poisoned training samples; (c) joint explanation reports.

## M7 Real-data readiness (never run here) — todo

Harden the DARPA TC, OpTC and Kellect loaders on hand-made schema fixtures; write configs and a step-by-step guide so that someone with the data on a suitable machine can run M2–M6. This repository's automated runs never execute them.

## M8 Paper and artifact — todo

Grow the LaTeX draft in `paper/` from synthetic results, presented as a synthetic-benchmark study with a real-data protocol; one command per table and figure; a CI workflow for the fast tests; `CITATION.cff`; an artifact-evaluation style reproduction guide.
