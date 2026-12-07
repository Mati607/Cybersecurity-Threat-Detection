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
