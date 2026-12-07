"""Recording of experiment results with their provenance.

Every experiment writes one directory ``research/results/<date>-<slug>/``
holding ``config.toml`` (the exact configuration), ``metrics.json`` (the
numbers) and ``env.json`` (git commit, interpreter, package versions, device,
wall time and peak resident memory).
"""

from __future__ import annotations

import datetime as dt
import json
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Dict, Iterable, Optional

TRACKED_PACKAGES = ("numpy", "scipy", "scikit-learn", "networkx", "torch", "torch_geometric", "gensim")


@dataclass
class RunRecorder:
    """Times a run and writes its config, metrics and environment.

    Not responsible for: running the experiment or choosing what to measure.
    """

    root: Path
    slug: str
    date: str = field(default_factory=lambda: dt.date.today().isoformat())
    started: float = field(default_factory=time.perf_counter)

    @property
    def directory(self) -> Path:
        """Output directory of this run."""
        return self.root / f"{self.date}-{self.slug}"

    def write(self, config_text: str, metrics: Dict, extra_env: Optional[Dict] = None) -> Path:
        """Write all three files and return the output directory."""
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "config.toml").write_text(config_text, encoding="utf-8")
        _write_json(self.directory / "metrics.json", metrics)
        env = environment(time.perf_counter() - self.started)
        env.update(extra_env or {})
        _write_json(self.directory / "env.json", env)
        return self.directory


def environment(wall_seconds: float) -> Dict:
    """Description of the machine and software the run used."""
    return {
        "git_sha": git_sha(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "device": "cpu",
        "packages": package_versions(TRACKED_PACKAGES),
        "wall_seconds": round(wall_seconds, 3),
        "peak_rss_bytes": peak_rss_bytes(),
    }


def git_sha() -> str:
    """Current commit, with ``-dirty`` appended when the tree has changes."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def package_versions(names: Iterable[str]) -> Dict[str, str]:
    """Installed versions of ``names``; missing packages are omitted."""
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def peak_rss_bytes() -> int:
    """Peak resident set size of this process (``ru_maxrss`` is KiB on Linux, bytes on macOS)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _write_json(path: Path, payload: Dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
