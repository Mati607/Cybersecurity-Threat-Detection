"""Tests for the FLASH detector experiment."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("tomllib")
pytest.importorskip("numpy")

from experiments.flash_detector import DetectorKind, DetectorSpec, run  # noqa: E402
from xpids.detectors import FlashDetector, VocabularyDetector  # noqa: E402

CONFIG = """seeds = [0, 1]
output_root = "{root}"
slug = "t"
[evaluation]
folds = 2
quantile = 0.9
[base]
train_sessions = 20
test_sessions = 10
test_attacks = 2
[detectors.flash]
kind = "flash"
embedding = {{ vector_size = 8, epochs = 1 }}
classifier = {{ hidden = 8, epochs = 5 }}
[detectors.vocabulary]
kind = "vocabulary"
[settings.tagged]
"""


def test_spec_builds_seeded_factories():
    spec = DetectorSpec.parse("f", {"kind": "flash", "classifier": {"symmetric": True}})
    assert spec.kind is DetectorKind.FLASH
    detector = spec.factory(seed=7)()
    assert isinstance(detector, FlashDetector) and detector.name == "f"
    assert detector.config.embedding.seed == 7 and detector.config.classifier.seed == 7
    assert detector.config.classifier.symmetric
    assert DetectorSpec.parse("v", {"kind": "vocabulary"}).factory(0) is VocabularyDetector


def test_spec_rejects_unknown_kind():
    with pytest.raises(ValueError):
        DetectorSpec.parse("x", {"kind": "magic"})


def test_run_records_rule_metrics_only_for_rule_detectors(tmp_path):
    config = tmp_path / "c.toml"
    config.write_text(CONFIG.format(root=tmp_path))
    out = run(config)
    metrics = json.loads((out / "metrics.json").read_text())
    tagged = metrics["settings"]["tagged"]
    assert [r["seed"] for r in tagged["per_seed"]] == [0, 1]
    flash, vocabulary = tagged["summary"]["flash"], tagged["summary"]["vocabulary"]
    assert flash["rule_recall"]["n"] == 2 and 0.0 <= flash["benign_type_accuracy"]["mean"] <= 1.0
    assert "rule_recall" not in vocabulary
    assert (out / "summary.csv").read_text().count("\n") == 3
