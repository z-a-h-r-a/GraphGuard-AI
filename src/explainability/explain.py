"""Explainability for individual transaction predictions.

Three attribution strategies, chosen per model family:

======================  ====================================================
Model                   Method
======================  ====================================================
XGBoost                 SHAP TreeExplainer (exact for tree ensembles)
Logistic regression     exact linear contribution (coef * scaled value)
GCN / GraphSAGE         gradient x input attribution on the input features
======================  ====================================================

Every explanation additionally includes **graph context**: the transaction's
neighbourhood, neighbour label composition and neighbour risk scores.

Honesty notes (also surfaced in the UI):
* These attributions describe *what the model relied on*, they are **not**
  causal statements about money laundering.
* Gradient x input is a local sensitivity measure, not a Shapley value.
* GNNExplainer (mask optimisation) is available offline via
  ``python -m src.explainability.explain --gnn-Explainer`` for a handful of
  nodes; it is too slow for interactive use on the full graph.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import REPORTS_DIR

METHOD_NOTES = {
    "shap": "SHAP TreeExplainer values: contribution of each feature to the "
    "model score relative to the average prediction. Correlated features "
    "share credit; values are not causal.",
    "linear": "Exact linear-model contribution (coefficient x standardised "
    "value). Additive on the log-odds scale; not causal.",
    "gradient_x_input": "Gradient x input attribution: local sensitivity of "
    "the fraud score to each input feature. Approximate, not a Shapley value, "
    "and not causal.",
}

_shap_explainer_cache: dict[str, Any] = {}


def _top_features(names: list[str], values: np.ndarray, k: int = 10) -> list[dict]:
    values = np.asarray(values, dtype=float)
    order = np.argsort(-np.abs(values))[:k]
    return [{"feature": names[i], "contribution": float(values[i])} for i in order]


def _neighborhood_context(predictor, node_idx: int) -> dict[str, Any]:
    """Neighbourhood facts shown next to every explanation."""
    data = predictor.data
    edge_index = data["edge_index_horizon"]
    src, dst = edge_index[0], edge_index[1]
    mask = (src == node_idx) | (dst == node_idx)
    neighbours = np.unique(np.concatenate([src[mask], dst[mask]]))
    neighbours = neighbours[neighbours != node_idx]
    labels = data["labels"][neighbours]
    probs = predictor.predict_proba("graphsage") if _has(predictor, "graphsage") else None
    return {
        "n_neighbors": len(neighbours),
        "n_illicit_neighbors": int((labels == 1).sum()),
        "n_licit_neighbors": int((labels == 0).sum()),
        "n_unknown_neighbors": int((labels == -1).sum()),
        "illicit_neighbor_share": (float((labels == 1).mean()) if len(labels) else 0.0),
        "neighbor_sample": [int(n) for n in neighbours[:20]],
        "neighbor_mean_fraud_prob": (
            float(np.mean(probs[neighbours])) if probs is not None and len(neighbours) else None
        ),
    }


def _has(predictor, model_name: str) -> bool:
    try:
        predictor._check_model(model_name)
        return True
    except Exception:
        return False


def _explain_tree(predictor, name: str, node_idx: int, k: int = 10) -> dict:
    import shap

    x = predictor._feature_matrix(name)
    names = predictor.data["feature_names"]
    model_path = predictor.models_dir / f"{name}.joblib"
    cache_key = f"{name}:{model_path.stat().st_mtime}"
    if cache_key not in _shap_explainer_cache:
        import joblib

        model = joblib.load(model_path)
        background = shap.sample(x, 200, random_state=42)
        _shap_explainer_cache.clear()
        _shap_explainer_cache[cache_key] = shap.TreeExplainer(model, background)
    explainer = _shap_explainer_cache[cache_key]
    shap_values = explainer.shap_values(x[node_idx : node_idx + 1])
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    values = np.asarray(shap_values).ravel()
    return {
        "method": "shap",
        "method_note": METHOD_NOTES["shap"],
        "top_features": _top_features(names, values, k),
    }


def _explain_linear(predictor, name: str, node_idx: int, k: int = 10) -> dict:
    import joblib

    model = joblib.load(predictor.models_dir / f"{name}.joblib")
    scaler = model.named_steps["scaler"]
    clf = model.named_steps["clf"]
    x = predictor._feature_matrix(name)
    names = predictor.data["feature_names"]
    x_scaled = scaler.transform(x[node_idx : node_idx + 1])
    contributions = (x_scaled * clf.coef_[0]).ravel()
    return {
        "method": "linear",
        "method_note": METHOD_NOTES["linear"],
        "top_features": _top_features(names, contributions, k),
    }


def _explain_gnn_gradient(predictor, name: str, node_idx: int, k: int = 10) -> dict:
    import torch

    from src.models.gcn import GCN
    from src.models.graphsage import GraphSAGE

    checkpoint = torch.load(
        predictor.models_dir / f"{name}.pt", map_location="cpu", weights_only=False
    )
    feature_set = checkpoint.get("feature_set", "full")
    x = np.asarray(
        predictor.data["features_past"] if feature_set == "past" else predictor.data["features"],
        dtype=np.float32,
    )
    from src.inference.predictor import _apply_norm

    x = _apply_norm(x, checkpoint)
    names = (
        predictor.data["feature_names_past"]
        if feature_set == "past"
        else predictor.data["feature_names"]
    )
    edge_index = (
        predictor.data["edge_index_horizon"]
        if checkpoint.get("edge_set", "horizon") == "horizon"
        else predictor.data["edge_index"]
    )
    cls = GCN if name == "gcn" else GraphSAGE
    model = cls(
        in_channels=checkpoint["in_channels"],
        hidden_channels=checkpoint["hidden_channels"],
        num_classes=2,
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint.get("dropout", 0.5),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    x_t = torch.from_numpy(x).clone().requires_grad_(True)
    e_t = torch.from_numpy(np.asarray(edge_index))
    logits = model(x_t, e_t)
    score = logits[node_idx, 1]
    model.zero_grad()
    score.backward()
    grad = x_t.grad[node_idx].detach().numpy()
    attribution = grad * x[node_idx]
    return {
        "method": "gradient_x_input",
        "method_note": METHOD_NOTES["gradient_x_input"],
        "top_features": _top_features(names, attribution, k),
    }


def explain_prediction(predictor, model_name: str, node_idx: int, k: int = 10) -> dict[str, Any]:
    """Full explanation payload for one transaction and one model."""
    record = predictor.predict_single(model_name, node_idx)

    if model_name == "xgboost":
        attribution = _explain_tree(predictor, model_name, node_idx, k)
    elif model_name == "logistic_regression":
        attribution = _explain_linear(predictor, model_name, node_idx, k)
    elif model_name in ("gcn", "graphsage"):
        attribution = _explain_gnn_gradient(predictor, model_name, node_idx, k)
    else:
        raise ValueError(f"unknown model {model_name}")

    context = _neighborhood_context(predictor, node_idx)
    return {
        **record,
        "attribution": attribution,
        "neighborhood": context,
        "disclaimer": (
            "Model attribution + neighbourhood statistics only. This is not a "
            "causal explanation and not a guarantee of fraud."
        ),
    }


# ----------------------------------------------------------------------
# Offline GNNExplainer run (too slow for interactive use on the full graph)
# ----------------------------------------------------------------------
def run_gnn_explainer(
    model_name: str = "graphsage",
    node_indices: list[int] | None = None,
    epochs: int = 100,
    out_path: Path | None = None,
) -> dict[str, Any]:
    """Optimise node/feature masks with PyG's GNNExplainer for a few nodes.

    Returns a JSON-serialisable payload. Failures (missing model, timeout,
    PyG API differences) are captured in the payload instead of raising.
    """
    from src.inference.predictor import FraudPredictor

    predictor = FraudPredictor()
    payload: dict[str, Any] = {"model": model_name, "nodes": [], "method": "GNNExplainer"}
    try:
        import torch
        from torch_geometric.explain import Explainer, GNNExplainer

        from src.models.gcn import GCN
        from src.models.graphsage import GraphSAGE

        checkpoint = torch.load(
            predictor.models_dir / f"{model_name}.pt",
            map_location="cpu",
            weights_only=False,
        )
        feature_set = checkpoint.get("feature_set", "full")
        x = np.asarray(
            predictor.data["features_past"]
            if feature_set == "past"
            else predictor.data["features"],
            dtype=np.float32,
        )
        from src.inference.predictor import _apply_norm

        x = _apply_norm(x, checkpoint)
        edge_index = np.asarray(predictor.data["edge_index_horizon"])
        cls = GCN if model_name == "gcn" else GraphSAGE
        model = cls(
            in_channels=checkpoint["in_channels"],
            hidden_channels=checkpoint["hidden_channels"],
            num_classes=2,
            num_layers=checkpoint["num_layers"],
            dropout=checkpoint.get("dropout", 0.5),
        )
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        labels = predictor.data["labels"]
        if node_indices is None:
            illicit = np.where(labels == 1)[0]
            rng = np.random.default_rng(42)
            node_indices = rng.choice(illicit, size=min(5, len(illicit)), replace=False).tolist()

        explainer = Explainer(
            model=model,
            algorithm=GNNExplainer(epochs=epochs, lr=0.01),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type=None,
            model_config=dict(
                mode="binary_classification",
                task_level="node",
                return_type="log_probs",
            ),
        )
        for node in node_indices:
            t0 = time.perf_counter()
            try:
                explanation = explainer(
                    torch.from_numpy(x),
                    torch.from_numpy(edge_index),
                    index=int(node),
                )
                node_mask = explanation.node_mask.cpu().numpy().ravel()
                names = (
                    predictor.data["feature_names_past"]
                    if feature_set == "past"
                    else predictor.data["feature_names"]
                )
                payload["nodes"].append(
                    {
                        "node_idx": int(node),
                        "tx_id": int(predictor.data["tx_ids"][node]),
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                        "top_features": _top_features(names, node_mask, 10),
                        "status": "ok",
                    }
                )
            except Exception as exc:  # pragma: no cover - defensive
                payload["nodes"].append(
                    {"node_idx": int(node), "status": "error", "error": str(exc)}
                )
        payload["note"] = (
            "GNNExplainer node masks indicate which input features the GNN "
            "used most for these nodes; they are not causal."
        )
    except Exception as exc:  # pragma: no cover - defensive
        payload["status"] = "unavailable"
        payload["error"] = str(exc)
        payload["note"] = (
            "GNNExplainer could not run in this environment; the app falls "
            "back to gradient x input attribution."
        )

    out_path = out_path or (REPORTS_DIR / "gnn_explanations.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run offline GNNExplainer explanations.")
    parser.add_argument("--model", default="graphsage")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--nodes", type=int, nargs="*", default=None)
    args = parser.parse_args()
    result = run_gnn_explainer(args.model, args.nodes, args.epochs)
    print(json.dumps(result, indent=2)[:2000])
