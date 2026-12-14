"""Tests for model definitions and the metric suite."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.baseline import (
    build_logistic_regression,
    build_xgboost,
    positive_class_weight,
)
from src.models.gcn import GCN
from src.models.graphsage import GraphSAGE
from src.training.evaluation import compute_metrics


@pytest.mark.parametrize("cls", [GCN, GraphSAGE])
def test_gnn_forward_produces_valid_probabilities(cls):
    torch.manual_seed(0)
    n, f = 24, 16
    x = torch.randn(n, f)
    # chain graph as [2, E]
    src = torch.arange(0, n - 1)
    dst = torch.arange(1, n)
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])

    model = cls(in_channels=f, hidden_channels=8, num_classes=2, num_layers=2, dropout=0.0)
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
        probs = torch.softmax(logits, dim=-1)

    assert logits.shape == (n, 2)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(n), atol=1e-5)
    assert ((probs >= 0) & (probs <= 1)).all()


def test_logistic_regression_pipeline_fits_and_predicts():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 6))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int)

    model = build_logistic_regression()
    model.fit(x, y)
    proba = model.predict_proba(x)

    assert proba.shape == (200, 2)
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert (proba >= 0).all() and (proba <= 1).all()
    # the model should learn the synthetic rule
    assert (proba.argmax(axis=1) == y).mean() > 0.9


def test_xgboost_fits_small_synthetic_problem():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(150, 5))
    y = (x[:, 2] > 0).astype(int)

    model = build_xgboost(n_estimators=10, max_depth=3)
    model.fit(x, y)
    proba = model.predict_proba(x)[:, 1]

    assert proba.shape == (150,)
    assert ((proba >= 0) & (proba <= 1)).all()
    # the synthetic rule is trivially separable: the model must learn it
    assert ((proba >= 0.5).astype(int) == y).mean() > 0.95


def test_positive_class_weight():
    labels = np.array([0, 0, 0, 1])
    assert positive_class_weight(labels) == pytest.approx(3.0)
    assert positive_class_weight(np.array([0, 0, 0])) == 1.0  # no positives -> 1.0


def test_compute_metrics_perfect_separation():
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.8, 0.9])
    m = compute_metrics(y_true, y_prob)

    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["confusion_matrix"] == {"tn": 2, "fp": 0, "fn": 0, "tp": 2}
    assert m["n_samples"] == 4
    assert m["positive_rate"] == pytest.approx(0.5)


def test_compute_metrics_threshold_controls_predictions():
    y_true = np.array([0, 1, 0, 1])
    y_prob = np.array([0.4, 0.6, 0.4, 0.6])
    m = compute_metrics(y_true, y_prob, threshold=0.7)
    assert m["confusion_matrix"]["tp"] == 0
    assert m["recall"] == 0.0
    assert m["precision"] == 0.0


def test_compute_metrics_rejects_single_class():
    with pytest.raises(ValueError):
        compute_metrics(np.ones(5), np.random.rand(5))


def test_compute_metrics_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        compute_metrics(np.array([0, 1]), np.array([0.1, 0.2, 0.3]))
