"""Synthetic provenance benchmark with planted attacks, contamination and poisoning."""

from xpids.synth.catalog import ATTACK_TEMPLATES, BENIGN_PROGRAMS, AttackTemplate, ProgramProfile
from xpids.synth.generator import Benchmark, BenchmarkConfig, BenchmarkGenerator, generate_benchmark

__all__ = [
    "ATTACK_TEMPLATES",
    "BENIGN_PROGRAMS",
    "AttackTemplate",
    "Benchmark",
    "BenchmarkConfig",
    "BenchmarkGenerator",
    "ProgramProfile",
    "generate_benchmark",
]
