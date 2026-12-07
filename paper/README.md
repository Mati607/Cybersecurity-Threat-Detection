# Paper draft

LaTeX source of the working paper on training-data attribution and subgraph explanations for provenance-graph intrusion detection. Every number in it comes from a result directory under `research/results/`, and every result so far is on the synthetic benchmark; real-data experiments have not been run.

Build (requires a TeX distribution; not built by the automated research runs):

```bash
cd paper && latexmk -pdf main.tex
```

Layout: `main.tex` (document), `sections/*.tex` (one file per section), `references.bib` (entries verified against Crossref or arXiv).
