"""Tests for the unified inference layer (FraudPredictor)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pytest
import torch

from src.inference.predictor import FraudPredictor, ModelNotFoundError, risk_band
from src.models.baseline import build_logistic_regression
from src.models.gcn import GCN


@pytest.fixture()
def predictor(tiny_dataset, tmp_path: Path) -> FraudPredictor:
    """FraudPredictor over the tiny fixture with one trained baseline."""
    processed = tiny_dataset["processed_dir"]
    models = tmp_path / "models"
    models.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)
    x = rng.normal(size=(48, 166)).astype(np.float32)
    labels = tiny_dataset["labels"]
    labelled = labels != -1
    model = build_logistic_regression()
    model.fit(x[labelled], labels[labelled])
    joblib.dump(model, models / "logistic_regression.joblib")

    return FraudPredictor(processed_dir=processed, models_dir=models)


def test_risk_band_thresholds():
    assert risk_band(0.05) == "Low risk"
    assert risk_band(0.30) == "Medium risk"
    assert risk_band(0.59) == "Medium risk"
    assert risk_band(0.60) == "High risk"
    assert risk_band(0.99) == "High risk"


def test_risk_band_custom_thresholds():
    th = {"medium": 0.1, "high": 0.2}
    assert risk_band(0.15, th) == "Medium risk"
    assert risk_band(0.25, th) == "High risk"


def test_available_models_reports_all_four(predictor):
    names = [m["name"] for m in predictor.available_models()]
    assert names == ["logistic_regression", "xgboost", "gcn", "graphsage"]
    kinds = {m["name"]: m["kind"] for m in predictor.available_models()}
    assert kinds["gcn"] == "gnn"
    assert kinds["xgboost"] == "baseline"
    flags = {m["name"]: m["available"] for m in predictor.available_models()}
    assert flags["logistic_regression"] is True
    assert flags["xgboost"] is False


def test_missing_model_raises_typed_error(predictor):
    with pytest.raises(ModelNotFoundError) as exc:
        predictor.predict_proba("xgboost")
    assert "make train-baseline" in str(exc.value)


def test_predict_proba_baseline_range_and_cache(predictor):
    probs = predictor.predict_proba("logistic_regression")
    assert probs.shape == (48,)
    assert ((probs >= 0) & (probs <= 1)).all()
    # second call is served from cache (same object)
    assert predictor.predict_proba("logistic_regression") is probs


def test_predict_returns_structured_record(predictor):
    record = predictor.predict_single("logistic_regression", 3)
    assert record["node_idx"] == 3
    assert record["model"] == "logistic_regression"
    assert 0.0 <= record["fraud_probability"] <= 1.0
    assert record["prediction"] in ("licit", "illicit")
    assert record["risk_band"] in ("Low risk", "Medium risk", "High risk")
    assert record["ground_truth"] in ("licit", "illicit", "unknown")


def test_predict_rejects_out_of_range_node(predictor):
    with pytest.raises(IndexError):
        predictor.predict_single("logistic_regression", 999)


def test_gnn_checkpoint_inference_path(predictor, tiny_dataset):
    """A saved GCN checkpoint must load and score every node."""
    model = GCN(in_channels=166, hidden_channels=8, num_classes=2, num_layers=2, dropout=0.0)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_name": "gcn",
            "in_channels": 166,
            "hidden_channels": 8,
            "num_layers": 2,
            "dropout": 0.0,
            "edge_set": "horizon",
            "feature_set": "full",
            "feature_mean": None,
            "feature_std": None,
        },
        predictor.models_dir / "gcn.pt",
    )

    probs = predictor.predict_proba("gcn")
    assert probs.shape == (48,)
    assert np.allclose(probs.sum(), probs.sum())  # finite
    assert np.isfinite(probs).all()
    assert ((probs >= 0) & (probs <= 1)).all()


def test_neighborhood_returns_capped_subgraph(predictor):
    nb = predictor.neighborhood(0, hops=2, max_nodes=10)
    assert nb["center"] == 0
    assert 1 <= len(nb["nodes"]) <= 10
    assert len(nb["edges"]) >= 1
    center = next(n for n in nb["nodes"] if n["is_center"])
    assert center["id"] == 0
    assert center["label_name"] in ("licit", "illicit", "unknown")
    assert nb["truncated"] is (len(nb["nodes"]) >= 10)


def test_neighborhood_rejects_unknown_node(predictor):
    with pytest.raises(IndexError):
        predictor.neighborhood(999)
