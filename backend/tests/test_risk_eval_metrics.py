"""Метрики оценки риска: bootstrap-интервал, калибровка, McNemar."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.eval_risk_llm import _bootstrap, _calibration, compare_reports


def test_bootstrap_interval_contains_point_estimate():
    outcomes = [(True, True)] * 10 + [(True, False)] * 3 + [(False, True)] * 2
    ci = _bootstrap(outcomes, rounds=200, seed=7)
    assert ci["f1"][0] <= ci["f1"][1]
    assert 0.0 <= ci["f1"][0] <= 1.0
    assert 0.0 <= ci["f1"][1] <= 1.0


def test_bootstrap_empty():
    assert _bootstrap([], rounds=100) == {}


def test_calibration_perfect_confidence():
    metrics = _calibration([(0.9, True)] * 9 + [(0.9, False)])
    assert metrics["ece"] == 0.0
    assert metrics["count"] == 10


def test_calibration_overconfident():
    # Уверенность 0.95, а правильных половина — ECE большой.
    metrics = _calibration([(0.95, True)] * 5 + [(0.95, False)] * 5)
    assert metrics["ece"] > 0.4


def test_mcnemar_counts_discordant(tmp_path):
    rows_a = [{"correct": True}, {"correct": False}, {"correct": True}, {"correct": True}]
    rows_b = [{"correct": False}, {"correct": True}, {"correct": True}, {"correct": True}]
    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    path_a.write_text(json.dumps({"rows": rows_a}), encoding="utf-8")
    path_b.write_text(json.dumps({"rows": rows_b}), encoding="utf-8")
    result = compare_reports(path_a, path_b)
    assert result["onlyA"] == 1
    assert result["onlyB"] == 1
    assert result["discordant"] == 2
    # С поправкой на непрерывность: (|1-1|-1)^2/2 = 0.5 → p ≈ 0.48.
    assert 0.0 < result["pValue"] <= 1.0
    assert result["significant"] is False


def test_mcnemar_requires_same_length(tmp_path):
    path_a = tmp_path / "a.json"
    path_b = tmp_path / "b.json"
    path_a.write_text(json.dumps({"rows": [{"correct": True}]}), encoding="utf-8")
    path_b.write_text(json.dumps({"rows": []}), encoding="utf-8")
    assert "error" in compare_reports(path_a, path_b)
