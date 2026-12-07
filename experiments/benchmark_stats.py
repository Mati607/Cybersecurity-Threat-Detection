"""Characterise the synthetic provenance benchmark across seeds and settings.

For every setting in the config and every seed, this generates a benchmark,
records its size, achieved corruption and vocabulary-lookup difficulty
statistics, checks that it is reproducible (same fingerprint when generated
twice) and that both graphs survive a round trip through the DARPA TC CDM
writer and loader, and times generation. Results are synthetic by
construction.

Run: ``python -m experiments.benchmark_stats --config configs/benchmark_stats.toml``
"""

from __future__ import annotations

import argparse
import hashlib
import statistics
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

from xpids.loaders import CdmVersion, dump_cdm_lines, parse_cdm_lines
from xpids.results import RunRecorder
from xpids.stats import benchmark_stats
from xpids.synth import BenchmarkConfig, generate_benchmark
from xpids.synth.generator import Benchmark


@dataclass(frozen=True)
class SeedResult:
    """Measurements for one (setting, seed) pair."""

    seed: int
    fingerprint: str
    reproducible: bool
    cdm_round_trip: bool
    generation_seconds: float
    stats: Dict

    def flat(self) -> Dict[str, float]:
        """Numeric statistics flattened to ``section.field`` keys."""
        values = {f"{section}.{key}": value for section, fields in self.stats.items()
                  for key, value in fields.items()}
        values["generation_seconds"] = self.generation_seconds
        return values


def round_trips(bench: Benchmark) -> bool:
    """Whether both graphs survive CDM serialisation and parsing unchanged."""
    for graph in (bench.train, bench.test):
        loaded = parse_cdm_lines(dump_cdm_lines(graph, CdmVersion.E3), CdmVersion.E3)
        if loaded.events != graph.events or loaded.nodes != graph.nodes:
            return False
    return True


def run_seed(config: BenchmarkConfig) -> SeedResult:
    """Generate, time, check and describe one benchmark."""
    started = time.perf_counter()
    bench = generate_benchmark(config)
    elapsed = time.perf_counter() - started
    again = generate_benchmark(config)
    return SeedResult(config.seed, bench.fingerprint(), again.fingerprint() == bench.fingerprint(),
                      round_trips(bench), round(elapsed, 4), benchmark_stats(bench).to_dict())


def summarise(results: List[SeedResult]) -> Dict[str, Dict[str, float]]:
    """Mean, sample standard deviation, min and max of every statistic over seeds."""
    flats = [r.flat() for r in results]
    summary = {}
    for key in flats[0]:
        values = [f[key] for f in flats]
        summary[key] = {
            "mean": statistics.fmean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
        }
    return summary


def run(config_path: Path) -> Path:
    """Run every setting and seed in ``config_path`` and record the results."""
    text = config_path.read_text(encoding="utf-8")
    spec = tomllib.loads(text)
    recorder = RunRecorder(Path(spec["output_root"]), spec["slug"])
    metrics: Dict[str, Dict] = {"settings": {}, "note": "synthetic benchmark; no real data"}
    for name, overrides in spec["settings"].items():
        results = [run_seed(BenchmarkConfig(seed=seed, **spec["base"], **overrides)) for seed in spec["seeds"]]
        metrics["settings"][name] = {
            "per_seed": [r.__dict__ for r in results],
            "summary": summarise(results),
            "all_reproducible": all(r.reproducible for r in results),
            "all_cdm_round_trips": all(r.cdm_round_trip for r in results),
        }
    script = Path(__file__).read_bytes()
    return recorder.write(text, metrics, {"experiment_script_sha256": hashlib.sha256(script).hexdigest()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark_stats.toml"))
    print(run(parser.parse_args().config))


if __name__ == "__main__":
    main()
