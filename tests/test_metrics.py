"""Tests for metric persistence, comparison tables and report generation."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.config import METRICS_DIR
from src.training.evaluation import (
    comparison_table,
    compute_metrics,
    load_all_metrics,
    save_metrics,
    write_experiment_report,
)


def _payload(name: str, pr_auc: float) -> dict:
    y_true = [0, 1, 0, 1]
    y_prob = [0.1, 0.9, 0.2, 0.8]
    return {
        "model": name,
        "kind": "baseline",
        "metrics": compute_metrics(np.array(y_true), np.array(y_prob)),
        "train_time_s": 1.5,
        "inference_time_s": 0.01,
        "inference_time_s_per_1k": 10.0,
        "y_true": y_true,
        "y_prob": y_prob,
        "pr_auc_override": pr_auc,
    }


def test_save_and_load_metrics_roundtrip(tmp_path):
    payload = _payload("demo", 0.5)
    payload["metrics"]["pr_auc"] = 0.5
    path = save_metrics(payload, "demo", out_dir=tmp_path)
    assert path.exists()

    loaded = load_all_metrics(tmp_path)
    assert set(loaded) == {"demo"}
    assert loaded["demo"]["metrics"]["pr_auc"] == 0.5


def test_load_all_metrics_skips_non_model_json(tmp_path):
    save_metrics(_payload("keep", 0.4), "keep", out_dir=tmp_path)
    (tmp_path / "comparison.json").write_text("[]", encoding="utf-8")
    (tmp_path / "dataset_stats.json").write_text("{}", encoding="utf-8")
    (tmp_path / "broken.json").write_text("not-json", encoding="utf-8")

    loaded = load_all_metrics(tmp_path)
    assert set(loaded) == {"keep"}


def test_comparison_table_sorted_by_pr_auc():
    low = _payload("low", 0.2)
    low["metrics"]["pr_auc"] = 0.2
    high = _payload("high", 0.8)
    high["metrics"]["pr_auc"] = 0.8

    table = comparison_table({"low": low, "high": high})
    assert table["model"].tolist() == ["high", "low"]
    assert list(table.columns) >= [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "train_time_s",
    ]


def test_comparison_table_empty_when_no_results():
    assert comparison_table({}).empty


def test_write_experiment_report_contains_measured_numbers(tmp_path):
    real_comparison = METRICS_DIR / "comparison.json"
    before = real_comparison.read_bytes() if real_comparison.exists() else None

    payload = _payload("demo", 0.5)
    payload["metrics"]["pr_auc"] = 0.4321
    reports_dir = tmp_path / "reports"
    metrics_dir = tmp_path / "metrics"
    report = write_experiment_report(
        {"demo": payload},
        stats={"n_nodes": 100, "n_edges": 200, "n_features": 166},
        out_dir=reports_dir,
        metrics_dir=metrics_dir,
    )

    text = report.read_text(encoding="utf-8")
    assert report.parent == reports_dir
    assert "0.4321" in text
    assert "100" in text

    written = json.loads((metrics_dir / "comparison.json").read_text(encoding="utf-8"))
    assert [row["model"] for row in written] == ["demo"]

    after = real_comparison.read_bytes() if real_comparison.exists() else None
    assert before == after, "report generation must not touch the committed artefacts"


def test_compute_metrics_pr_auc_prefers_positive_class_scores():
    y_true = np.array([0, 0, 0, 1, 1])
    good = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    bad = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    assert compute_metrics(y_true, good)["pr_auc"] > compute_metrics(y_true, bad)["pr_auc"]


def test_compute_metrics_confusion_matrix_consistency():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.9, 0.2, 0.4, 0.7, 0.6, 0.1])
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    cm = m["confusion_matrix"]
    assert sum(cm.values()) == len(y_true)
    assert cm["tp"] + cm["fn"] == int(y_true.sum())
    assert m["accuracy"] == pytest.approx((cm["tn"] + cm["tp"]) / len(y_true))


def test_metrics_payload_is_json_serialisable():
    payload = _payload("demo", 0.5)
    text = json.dumps(payload)
    assert json.loads(text)["model"] == "demo"
