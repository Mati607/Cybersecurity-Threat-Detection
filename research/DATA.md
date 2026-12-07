# Data

This repository's automated research runs use **only synthetic data** produced by `xpids.synth`, plus small hand-made fixtures under `tests/xpids/fixtures/` that follow the DARPA TC CDM JSON field layout but contain no real records. No dataset is stored in this repository, and none should be committed.

This page records where the real datasets used by the FLASH notebooks in `system/` come from, so that someone with access to them and a suitable machine can run the pipeline. The links below are the ones given in this repository's `README.md` and notebooks; check each source's own terms before use. Where this page says a license or term is not stated, it means the repository does not state one, not that none exists.

## Synthetic benchmark (used for every result here)

- Generator: `xpids/synth/` (`generate_benchmark(BenchmarkConfig(...))`).
- Format: `xpids.graph.ProvenanceGraph` objects; `xpids.loaders.dump_cdm_lines` writes them as CDM JSON lines that the real-data loader reads back.
- Ground truth: `xpids.truth.GroundTruth` (attack chains, contaminated and poisoned training processes, flipped labels, noise events).
- All names are synthetic; external addresses are from the RFC 5737 documentation ranges.

## DARPA Transparent Computing, Engagement 3 (CADETS, THEIA, TRACE)

- Source given in `README.md`: a Google Drive folder (https://drive.google.com/drive/folders/1fOCY3ERsEmXmvDekG-LUUSjfWs6TRdp). The E3 notebooks download preprocessed files from Google Drive with `gdown`.
- Format: CDM version 18 Avro records serialised as JSON lines (record names `com.bbn.tc.schema.avro.cdm18.*`), usually distributed as `.json.tar.gz` archives.
- Loader: `xpids.loaders.load_cdm_file(path, CdmVersion.E3)`, which reads one extracted JSON-lines file.
- Expected local layout (suggested, never created by this repository's runs): `data/darpa_tc/e3/<host>/*.json`.
- Splits used by the notebooks: CADETS trains on events before 2018-04-04 00:00 and tests on 2018-04-13 00:00–23:00; THEIA trains before 2018-04-04 and tests on 2018-04-12 00:00–23:00 (see the notebooks for the others).
- License or terms: not stated in this repository.

## DARPA Transparent Computing, Engagement 5 (CADETS)

- Source given in `README.md`: a Google Drive folder (https://drive.google.com/drive/folders/1okt4AYElyBohW4XiOBqmsvjwXsnUjLVf).
- Format: CDM version 20 JSON lines (`com.bbn.tc.schema.avro.cdm20.*`).
- Loader: `xpids.loaders.load_cdm_file(path, CdmVersion.E5)`.
- Expected local layout (suggested): `data/darpa_tc/e5/<host>/*.json`.
- License or terms: not stated in this repository.

## DARPA OpTC

- Source given in `README.md`: https://github.com/FiveDirections/OpTC-data.
- Format: eCAR JSON events, which differ from CDM. No loader exists yet (milestone M7).
- License or terms: see the source repository; not restated here.

## Kellect

- Used by `system/Training_data_attribution_methods/Kellect_Flash*.ipynb`. This repository does not link a source for it; a loader and a source reference are milestone M7 work.
- License or terms: not stated in this repository.

## Rules for this repository

- Never commit dataset files, model checkpoints or caches. Fixtures stay under 200 KB in total and must be hand-written.
- Every reported result says which data it was measured on. So far that is always the synthetic benchmark.
