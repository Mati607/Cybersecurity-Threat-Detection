# Lab notebook

One entry per working session, newest last. Every number links to the result files that produced it. All results are on the synthetic benchmark.

## 2026-12-07 — M1 foundation: data model, synthetic benchmark, CDM loader

**Question.** Can we build a provenance benchmark whose attacks, contamination, poisoning and label noise are known exactly, in the same event format the FLASH notebooks consume, and how hard is it before any detector exists?

**Built.**
- `xpids/graph.py`: provenance nodes, events and graphs. Node order, node tokens, edge index and class labels follow `prepare_graph` in `system/Training_data_attribution_methods/E3_Cadets_attri.ipynb`; `without_exec` is the removal unit of that notebook's leave-one-out loop.
- `xpids/truth.py`: attack chains (step events, created nodes, processes, entry process), poisoned samples, benign-noise events and flipped training labels.
- `xpids/synth/`: generator with 13 benign program profiles and 4 attack templates (`webshell_exfil`, `phishing_dropper`, `privesc_tamper`, `credential_harvest`). Each attack enters through a hijacked instance of a benign program that first behaves normally. Contamination plants whole chains in the training window; poisoning plants lone benign-labelled processes that repeat one template's malicious role; label noise flips node-type labels. External addresses are RFC 5737 documentation addresses.
- `xpids/loaders/darpa_tc.py`: CDM 18/20 JSON parser ported from the notebook's `query_json`/`stitch` cells, plus a writer. Tested only on two hand-made fixtures (about 5 KB) and on synthetic round trips.
- `xpids/stats.py`, `xpids/results.py`, `experiments/benchmark_stats.py`, `configs/benchmark_stats.toml`.

**Commands.**
```
light python -m pytest -o addopts= -q tests/xpids
/usr/bin/time -l light python -m experiments.benchmark_stats --config configs/benchmark_stats.toml
```
(`light` runs the command at background priority with two threads.) Load average before the run was 3.45 and free memory 66%, so the experiment ran. Wall time 2.30 s, peak resident memory 33.8 MB ([env.json](research/results/2026-12-07-benchmark-stats/env.json), [time_l.txt](research/results/2026-12-07-benchmark-stats/time_l.txt)).

**Results** ([metrics.json](research/results/2026-12-07-benchmark-stats/metrics.json), 3 seeds per setting, mean ± sample standard deviation; synthetic benchmark).

| Setting | Train nodes | Test nodes | Malicious test nodes / processes | Achieved corruption | Malicious procs with unseen token | Benign procs with unseen token |
|---|---|---|---|---|---|---|
| clean | 406.3 ± 12.5 | 235.0 ± 21.2 | 20 / 10 | — | 0.900 ± 0.000 | 0.212 ± 0.056 |
| contamination 0.05 | 440.7 ± 13.7 | 232.3 ± 22.8 | 20 / 10 | 0.0516 ± 0.0013 of train processes | 0.800 ± 0.000 | 0.212 ± 0.056 |
| poison 0.05 | 438.3 ± 12.5 | 231.0 ± 19.7 | 20 / 10 | 0.0516 ± 0.0013 of train processes | 0.900 ± 0.000 | 0.212 ± 0.056 |
| label noise 0.05 | 406.3 ± 12.5 | 235.0 ± 21.2 | 20 / 10 | 0.0509 ± 0.0002 of train nodes | 0.900 ± 0.000 | 0.212 ± 0.056 |
| all three at 0.05 | 468.7 ± 13.7 | 234.3 ± 21.9 | 20 / 10 | 0.0490 / 0.0490 / 0.0505 | 0.833 ± 0.058 | 0.212 ± 0.056 |

Every setting and seed was reproducible (identical fingerprint when generated twice) and both graphs survived the CDM write–parse round trip unchanged. Generation takes about 0.02 s per benchmark.

**Interpretation and caveats.**
- The benchmark in its current form is largely separable by a vocabulary lookup: 80–90% of malicious test processes carry a token absent from training, against 15–25% of benign test processes. The main cause is the per-chain random tag in attack-created paths. Detector results on this setting would overstate what a detector learns; a harder variant is the next M1 item.
- Contamination lowers the malicious unseen-token fraction from 0.90 to 0.80, because chains of the same template in the training window make some attack tokens familiar. Poisoning lowers the fraction of malicious processes with an unseen executable name from 0.40 to 0.20 but leaves the token fraction unchanged, again because poisoned samples use fresh tags.
- In the combined setting, achieved contamination and poisoning (0.049) fall slightly below the 0.05 target because each is computed over the final training process count, which the other corruption enlarges.
- The diagnostic is descriptive. It is not a detector evaluation.
- The `env.json` git SHA is the commit with the library code; the experiment script itself is pinned by its SHA-256 in `env.json` and is committed in the following commit.

**Next step.** Add the harder benchmark variant (benign-looking attack artefact names), then start M2 with the FLASH-style detector and a vocabulary-lookup baseline, so the baseline quantifies how much of any detector's score the vocabulary shortcut explains.

## 2026-12-08 — Camouflaged benchmark variants and token baseline detectors

**Question.** The 2026-12-07 characterisation found that a training-vocabulary lookup separates most planted attacks, largely because attack artefacts carry random tags. If attacks reuse benign-looking names and addresses, how much do token-only detectors still catch, and how much does training-window corruption cost them? This fixes the baselines that later graph detectors and attribution methods are compared against.

**Built.**
- `Camouflage` levels in `xpids/synth/catalog.py`, applied by the generator to test chains, contamination and poison alike: `none` (the M1 benchmark, bit-for-bit unchanged), `names` (tagged paths become `{n}` paths that benign programs also write, such as `/tmp/download-{n}`; attack-only executables such as `kworkerd` and `pwnkit-<tag>` run under benign program names) and `full` (additionally every attack flow goes to an address and port that a benign program uses). Each attack template declares its disguise; validation rejects incomplete or non-benign disguises. Attack structure, step actions and labels are unchanged; only names and addresses change. The benign part of a benchmark is identical across camouflage levels for the same seed, so the settings below differ only in the planted activity.
- `xpids/detectors/`: a `NodeDetector` interface and three token baselines. `vocabulary` scores the fraction of a node's distinct tokens unseen in training. `token_rarity` scores the mean surprisal of a node's distinct tokens among training nodes of its type. `naive_bayes_type` applies FLASH's decision rule (anomalous when a node-type classifier disagrees with the true type) with a multinomial naive Bayes classifier over token counts instead of Word2Vec and GraphSAGE.
- `xpids/evaluation.py`: ROC AUC and average precision (tie-aware), process-level precision, recall, F1 and false alarms at a threshold calibrated only on the training window (upper 0.95 quantile of 5-fold out-of-fold training-process scores), and per-chain and per-template detection.
- `experiments/baseline_detectors.py`, `configs/baseline_detectors.toml`.

**Commands.**
```
light python -m pytest -o addopts= -q tests/xpids
/usr/bin/time -l light python -m experiments.baseline_detectors --config configs/baseline_detectors.toml
```
Load average before the run was 2.16 and free memory 64%, so the experiment ran. Wall time 3.08 s, peak resident memory 46.3 MB ([env.json](results/2026-12-08-baseline-detectors/env.json), [time_l.txt](results/2026-12-08-baseline-detectors/time_l.txt)).

**Results** ([metrics.json](results/2026-12-08-baseline-detectors/metrics.json), [summary.csv](results/2026-12-08-baseline-detectors/summary.csv)). Synthetic benchmark, 5 seeds, mean ± sample standard deviation. Each test window holds 8 attack chains (two of each template) with 20 malicious processes among 88–104 test processes. Metrics are process-level; "chains" is the fraction of chains with at least one flagged process.

| Setting | Detector | ROC AUC | AP | Precision | Recall | F1 | Chains |
|---|---|---|---|---|---|---|---|
| tagged | vocabulary | 0.905 ± 0.014 | 0.827 ± 0.021 | 0.803 ± 0.074 | 0.720 ± 0.044 | 0.758 ± 0.052 | 1.000 ± 0.000 |
| tagged | token_rarity | 0.915 ± 0.027 | 0.847 ± 0.040 | 0.787 ± 0.123 | 0.740 ± 0.054 | 0.758 ± 0.065 | 1.000 ± 0.000 |
| tagged | naive_bayes_type | 0.285 ± 0.062 | 0.154 ± 0.021 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| names | vocabulary | 0.899 ± 0.017 | 0.797 ± 0.047 | 0.796 ± 0.081 | 0.700 ± 0.070 | 0.744 ± 0.071 | 1.000 ± 0.000 |
| names | token_rarity | 0.903 ± 0.029 | 0.800 ± 0.062 | 0.748 ± 0.132 | 0.580 ± 0.083 | 0.645 ± 0.066 | 1.000 ± 0.000 |
| full | vocabulary | 0.866 ± 0.028 | 0.693 ± 0.058 | 0.706 ± 0.103 | 0.420 ± 0.044 | 0.525 ± 0.059 | 0.800 ± 0.111 |
| full | token_rarity | 0.862 ± 0.034 | 0.714 ± 0.062 | 0.707 ± 0.138 | 0.460 ± 0.054 | 0.548 ± 0.037 | 0.900 ± 0.136 |
| full + 5% contamination + 5% poison | vocabulary | 0.781 ± 0.052 | 0.427 ± 0.106 | 0.177 ± 0.266 | 0.050 ± 0.070 | 0.077 ± 0.111 | 0.125 ± 0.176 |
| full + 5% contamination + 5% poison | token_rarity | 0.771 ± 0.037 | 0.507 ± 0.104 | 0.603 ± 0.280 | 0.150 ± 0.050 | 0.230 ± 0.066 | 0.375 ± 0.125 |

The naive Bayes type rule behaves the same in every setting (ROC AUC between 0.271 and 0.287, no malicious process flagged); its rows for the last three settings are in `summary.csv`. False-alarm rates at the calibrated threshold were 0.047 ± 0.018 (vocabulary), 0.057 ± 0.037 (token rarity; 0.036 ± 0.028 with corruption) and 0.035 ± 0.013 to 0.037 ± 0.007 (naive Bayes) of benign test processes, close to the 0.05 target of the training-only calibration.

Difficulty statistics of the same benchmarks: the fraction of malicious test processes whose executable never ran in training falls from 0.40 (tagged) to 0.10 (names and full; the remaining processes run `sh`, a standard shell that no benign profile starts) and to 0.00 with contamination. The fraction of malicious test processes with any unseen token stays at 0.90 under both camouflage levels (0.81 ± 0.02 with corruption), against 0.20 ± 0.04 for benign test processes.

**Interpretation and caveats.**
- Camouflaging names alone removes the unseen-executable shortcut but barely moves ranking quality (vocabulary ROC AUC 0.905 to 0.899), because attack processes still touch tokens that no benign process in training touches: sensitive files (`/etc/shadow`, `/etc/sudoers`, `~/.ssh/id_rsa`, `~/.aws/credentials`), rare actions (`EVENT_MODIFY_FILE_ATTRIBUTES`, `EVENT_UNLINK`) and attack addresses. Routing flows to benign peers lowers vocabulary recall from 0.72 to 0.42 and ROC AUC to 0.866. The remaining signal is behavioural rather than an artefact of naming, but it is still a per-token signal; a further variant in which benign programs occasionally touch the same sensitive files would test whether a detector needs context (which program, in which order) rather than token identity.
- Five percent contamination plus five percent poison, under full camouflage, cuts vocabulary recall from 0.42 to 0.05 and chain detection from 0.80 to 0.13, and token-rarity recall from 0.46 to 0.15. Contaminated and poisoned processes put the attack tokens into the training vocabulary. This is the effect that the attribution and cleaning experiments of M3 and M6 must undo, and it gives them a measurable target on this benchmark.
- The naive Bayes type rule ranks malicious processes below benign ones (ROC AUC about 0.28). Every event adds the same token group to both of its endpoints, so class-level token distributions differ little between node types, and attack processes, which perform many events, are classified as processes with high confidence. This is a negative result for the type-disagreement rule without positional encoding and graph context; it is not evidence about FLASH, which this run does not reimplement.
- At the process level, the one-standard-deviation intervals of the two token baselines overlap on every metric in every setting, so 5 seeds do not separate them; the largest mean gaps are recall under name camouflage (vocabulary 0.70, token rarity 0.58) and F1 under corruption (token rarity 0.23, vocabulary 0.08). Over all test nodes (files and flows included), vocabulary ranks better than token rarity in every setting by more than the sum of the two standard deviations: node ROC AUC 0.914 against 0.856 (tagged), 0.890 against 0.814 (names), 0.732 against 0.647 (full) and 0.689 against 0.532 (full with corruption).
- Thresholds are set without test data, so precision and recall depend on that calibration as much as on ranking quality; ROC AUC and AP are the threshold-free comparison.
- The calibration and the experiment are cheap: each detector takes under 0.05 s per benchmark including 5 out-of-fold fits.

**Next step.** Start the FLASH-style graph detector (Word2Vec token embeddings with positional encoding and a small GraphSAGE type classifier, CPU only) and evaluate it with the same harness and settings, so it is compared against today's baselines on identical benchmarks. Before that, or alongside it, consider the sensitive-file variant described above.

## 2026-12-11 — FLASH-style graph detector

**Question.** Does a reimplementation of FLASH's detector (learned token embeddings, positional encoding and a GraphSAGE node-type classifier with the type-disagreement rule) separate planted attacks better than the token baselines of 2026-12-08, and does it hold up when the training window is contaminated and poisoned? This is the detector that the attribution methods of M3 will explain.

**Built.**
- `xpids/embeddings.py`: skip-gram Word2Vec with negative sampling in numpy (30 dimensions, window 5, as in the notebooks' `Word2Vec` cell), mini-batch updates, deterministic per seed; the notebooks' sinusoidal `PositionalEncoder` and `infer` (unknown tokens dropped before positions are assigned, mean of encoded vectors). `xpids/numeric.py` holds a fast scatter-add.
- `xpids/sage.py`: the notebooks' `GCN` module (two `SAGEConv` layers with mean aggregation and `normalize=True`, 32 hidden units, ReLU, dropout 0.5, softmax output, cross-entropy applied to the softmax output as in the notebook, full-batch Adam with learning rate 0.01 and weight decay 5e-4 for 100 epochs) with hand-derived gradients. `loss_and_gradients` accepts a node subset, which TracIn and influence functions will need. Tests check the gradients against central finite differences for both loss variants and both edge directions.
- `xpids/detectors/flash.py`: `FlashDetector` scores `1 - P(true type)` and exposes the notebooks' rule (`flag = pred != y`) as `rule_flags`; the naive Bayes type detector now exposes the same rule. Edges follow the event direction by default; `symmetric = true` adds reverse edges as an ablation.
- `experiments/flash_detector.py`, `configs/flash_detector.toml`: the 2026-12-08 settings, seeds and calibration, with the FLASH-style detector, its symmetric ablation and the three baselines, plus the rule's recall, false-alarm rate, chain detection and benign type accuracy.

**Commands.**
```
light python -m pytest -o addopts= -q tests/xpids
/usr/bin/time -l light python -m experiments.flash_detector --config configs/flash_detector.toml
```
Load average before the run was 1.46 and free memory 80%, so the experiment ran. Wall time 287 s, peak resident memory 99.2 MB ([env.json](results/2026-12-11-flash-detector/env.json), [time_l.txt](results/2026-12-11-flash-detector/time_l.txt)). One FLASH-style evaluation (five out-of-fold fits for calibration plus the final fit) takes 6.2–8.1 s per benchmark.

**Results** ([metrics.json](results/2026-12-11-flash-detector/metrics.json), [summary.csv](results/2026-12-11-flash-detector/summary.csv)). Synthetic benchmark, 5 seeds, mean ± sample standard deviation, process level; precision, recall and chains at the training-calibrated threshold.

| Setting | Detector | ROC AUC | AP | Precision | Recall | Chains |
|---|---|---|---|---|---|---|
| tagged | flash | 0.720 ± 0.045 | 0.656 ± 0.046 | 0.856 ± 0.187 | 0.490 ± 0.074 | 0.725 ± 0.056 |
| tagged | flash_symmetric | 0.593 ± 0.077 | 0.288 ± 0.033 | 0.248 ± 0.058 | 0.300 ± 0.166 | 0.550 ± 0.227 |
| tagged | vocabulary | 0.905 ± 0.014 | 0.828 ± 0.022 | 0.803 ± 0.074 | 0.720 ± 0.045 | 1.000 ± 0.000 |
| tagged | token_rarity | 0.916 ± 0.027 | 0.848 ± 0.040 | 0.787 ± 0.124 | 0.740 ± 0.055 | 1.000 ± 0.000 |
| full | flash | 0.687 ± 0.038 | 0.597 ± 0.050 | 0.838 ± 0.207 | 0.420 ± 0.045 | 0.550 ± 0.112 |
| full | flash_symmetric | 0.527 ± 0.085 | 0.244 ± 0.078 | 0.158 ± 0.099 | 0.200 ± 0.150 | 0.350 ± 0.205 |
| full | vocabulary | 0.867 ± 0.029 | 0.693 ± 0.058 | 0.706 ± 0.104 | 0.420 ± 0.045 | 0.800 ± 0.112 |
| full | token_rarity | 0.862 ± 0.035 | 0.715 ± 0.063 | 0.707 ± 0.139 | 0.460 ± 0.055 | 0.900 ± 0.137 |
| full + 5% contamination + 5% poison | flash | 0.698 ± 0.047 | 0.543 ± 0.095 | 0.871 ± 0.138 | 0.210 ± 0.102 | 0.400 ± 0.137 |
| full + 5% contamination + 5% poison | flash_symmetric | 0.434 ± 0.082 | 0.214 ± 0.024 | 0.085 ± 0.062 | 0.070 ± 0.045 | 0.175 ± 0.112 |
| full + 5% contamination + 5% poison | vocabulary | 0.781 ± 0.052 | 0.428 ± 0.106 | 0.177 ± 0.267 | 0.050 ± 0.071 | 0.125 ± 0.177 |
| full + 5% contamination + 5% poison | token_rarity | 0.771 ± 0.038 | 0.508 ± 0.104 | 0.604 ± 0.281 | 0.150 ± 0.050 | 0.375 ± 0.125 |

Name camouflage rows (flash ROC AUC 0.695 ± 0.053, recall 0.400 ± 0.079) are in `summary.csv` and the paper draft. Threshold-free type-disagreement rule, same runs:

| Setting | Classifier | Malicious processes flagged | Benign processes flagged | Chains | Benign node type accuracy |
|---|---|---|---|---|---|
| tagged | flash | 0.420 ± 0.084 | 0.005 ± 0.011 | 0.600 ± 0.137 | 0.972 ± 0.014 |
| tagged | naive_bayes_type | 0.040 ± 0.022 | 0.425 ± 0.064 | 0.100 ± 0.056 | 0.741 ± 0.037 |
| full | flash | 0.340 ± 0.042 | 0.005 ± 0.011 | 0.525 ± 0.056 | 0.970 ± 0.013 |
| full | naive_bayes_type | 0.080 ± 0.067 | 0.425 ± 0.064 | 0.150 ± 0.105 | 0.740 ± 0.037 |
| full + corruption | flash | 0.110 ± 0.022 | 0.002 ± 0.005 | 0.250 ± 0.000 | 0.958 ± 0.023 |
| full + corruption | naive_bayes_type | 0.090 ± 0.055 | 0.428 ± 0.063 | 0.225 ± 0.137 | 0.751 ± 0.032 |

Per-template chain detection under full camouflage, mean over seeds (`detected_by_template` in `metrics.json`): flash detects `phishing_dropper` 1.0, `webshell_exfil` 1.0, `privesc_tamper` 0.2, `credential_harvest` 0.0; vocabulary 0.2, 1.0, 1.0, 1.0. With corruption: flash 0.8, 0.8, 0.0, 0.0; vocabulary 0.1, 0.0, 0.0, 0.4.

**Interpretation and caveats.**
- The FLASH-style detector ranks malicious processes worse than both token baselines in every setting. Without corruption the gap exceeds the sum of the standard deviations (for example 0.687 ± 0.038 against 0.867 ± 0.029 under full camouflage); with corruption the mean is still lower but the one-standard-deviation intervals overlap (0.698 ± 0.047 against 0.781 ± 0.052 and 0.771 ± 0.038). On this benchmark, token identity is still the stronger ranking signal.
- Its ranking barely moves under 5% contamination and 5% poisoning (0.687 to 0.698 ROC AUC), while both token baselines lose about 0.09. Its calibrated recall still halves (0.42 to 0.21) and its rule recall falls from 0.34 to 0.11, so corruption does hurt it; with five seeds, its recall under corruption (0.210 ± 0.102) is not separated from token rarity (0.150 ± 0.050). Its precision under corruption (0.871 ± 0.138) is above vocabulary (0.177 ± 0.267), with overlapping intervals against token rarity (0.604 ± 0.281).
- The detectors are complementary by template: the graph detector finds every `phishing_dropper` chain, which the vocabulary baseline mostly misses under full camouflage, and finds no `credential_harvest` chain. A possible reason, not yet tested, is that the classifier predicts node types from token and neighbourhood profiles, and a credential-harvest process still looks like a process to it; the M5 explanations should show which features drive these predictions. This makes the detector a useful second subject for attribution, since the training data behind its decisions differs from the token baselines'.
- The notebook rule with learned embeddings and graph context is a high-precision, low-recall detector here (benign false-alarm rate at most 0.005 on average). The same rule with naive Bayes over token counts flags 42.5% of benign processes, so on this benchmark the embeddings and graph context account for the rule's precision.
- Symmetric edges hurt in every setting. A plausible but untested explanation is that with reverse edges an acting process averages the many file and flow nodes it touches, which blurs what distinguishes its type. On this benchmark the ablation supports keeping the notebooks' directed edges.
- Deviations from the notebooks: five skip-gram epochs with mini-batch updates instead of 300 gensim epochs, so embeddings differ from the notebooks', and the score `1 - P(true type)` is ours; the notebooks use only the rule. Whether the ranking gap depends on the shorter embedding schedule is not tested yet; the roadmap lists it.
- The tagged, name-camouflaged and fully camouflaged settings share the same training window for a given seed (camouflage changes only planted activity, and these settings plant none in training), so the FLASH-style model and its benign false-alarm rate are identical across them.
- `env.json` records `974658a-dirty`: the code at commit 974658a, with the working tree differing only in the paper files `paper/references.bib` and `paper/sections/flash.tex`, which were edited while the experiment ran and which the experiment does not read. The experiment script is pinned by its SHA-256 in `env.json`.
- The baseline rows reproduce the 2026-12-08 per-seed values exactly. The 2026-12-08 tables in this notebook and the paper truncated means and standard deviations to three decimals instead of rounding them (for example vocabulary AP 0.827 for 0.8278); the paper table is corrected here, and every difference is at most 0.001.
- Added two references, each checked against the arXiv API: arXiv:1310.4546 (negative sampling) and arXiv:1412.6980 (Adam).

**Next step.** Start M3: port the notebooks' leave-one-out attribution (remove all training events of one executable, retrain, measure the change in malicious processes' scores) for both the FLASH-style detector and the token rarity baseline, generalised to leave-group-out over training processes, on a small benchmark where exact retraining fits the budget. Then add TracIn using `loss_and_gradients`.
