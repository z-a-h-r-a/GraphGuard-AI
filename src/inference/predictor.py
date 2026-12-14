"""Unified inference layer used by the Streamlit app and the CLI.

Loads processed data + trained artefacts lazily, runs single-transaction or
batch predictions for any available model, and returns structured results with
a risk interpretation.

Missing model files never crash the app: ``available_models()`` reports what
exists and ``predict()`` raises a typed ``ModelNotFoundError`` with guidance.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    RISK_THRESHOLDS,
)
from src.data.preprocessing import load_processed

MODEL_ORDER = [
    "logistic_regression",
    "xgboost",
    "gcn",
    "graphsage",
]


class ModelNotFoundError(FileNotFoundError):
    """Raised when a requested model artefact is missing on disk."""


def risk_band(probability: float, thresholds: dict[str, float] | None = None) -> str:
    """Map a fraud probability to Low / Medium / High risk."""
    th = thresholds or RISK_THRESHOLDS
    if probability >= th["high"]:
        return "High risk"
    if probability >= th["medium"]:
        return "Medium risk"
    return "Low risk"


def _model_kind(name: str) -> str:
    return "gnn" if name in ("gcn", "graphsage") else "baseline"


def _apply_norm(x: np.ndarray, checkpoint: dict) -> np.ndarray:
    """Apply the train-period z-score stored in a GNN checkpoint (no-op if absent)."""
    mean = checkpoint.get("feature_mean")
    std = checkpoint.get("feature_std")
    if mean is None or std is None:
        return x
    mean = np.asarray(mean, dtype=np.float32)
    std = np.asarray(std, dtype=np.float32)
    return (x - mean) / std


class FraudPredictor:
    """Predictor over the processed Elliptic graph and trained models."""

    def __init__(
        self,
        processed_dir: Path = PROCESSED_DIR,
        models_dir: Path = MODELS_DIR,
        edge_set: str = "horizon",
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.models_dir = Path(models_dir)
        self.edge_set = edge_set
        self._data: dict[str, Any] | None = None
        self._baseline_cache: dict[str, Any] = {}
        self._gnn_cache: dict[str, dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # lazy data loading
    # ------------------------------------------------------------------
    @property
    def data(self) -> dict[str, Any]:
        if self._data is None:
            if not (self.processed_dir / "dataset_stats.json").exists():
                raise FileNotFoundError("Processed data not found. Run `make preprocess` first.")
            self._data = load_processed(self.processed_dir, feature_set="full")
            self._data["features_past"] = np.load(
                self.processed_dir / "node_features_past.npy", mmap_mode="r"
            )
            self._data["feature_names_past"] = json.loads(
                (self.processed_dir / "feature_names_past.json").read_text(encoding="utf-8")
            )
        return self._data

    @property
    def stats(self) -> dict[str, Any]:
        return self.data["stats"]

    # ------------------------------------------------------------------
    # model registry
    # ------------------------------------------------------------------
    def available_models(self) -> list[dict[str, Any]]:
        """Describe every model we know about and whether it can be loaded."""
        out = []
        for name in MODEL_ORDER:
            kind = _model_kind(name)
            if kind == "baseline":
                path = self.models_dir / f"{name}.joblib"
            else:
                path = self.models_dir / f"{name}.pt"
            metrics_path = Path(self.processed_dir).parent / "outputs" / "metrics" / f"{name}.json"
            out.append(
                {
                    "name": name,
                    "kind": kind,
                    "available": path.exists(),
                    "path": str(path),
                    "has_metrics": metrics_path.exists(),
                }
            )
        return out

    def _check_model(self, name: str) -> None:
        kind = _model_kind(name)
        path = self.models_dir / (f"{name}.joblib" if kind == "baseline" else f"{name}.pt")
        if not path.exists():
            raise ModelNotFoundError(
                f"Model '{name}' is not trained yet (expected {path}). "
                f"Run `make train-baseline` / `make train-gnn`, or use "
                f"`make evaluate` to see which models are available."
            )

    # ------------------------------------------------------------------
    # feature matrix per model
    # ------------------------------------------------------------------
    def _feature_matrix(self, name: str) -> np.ndarray:
        feature_set = "full"
        metrics_path = Path(self.processed_dir).parent / "outputs" / "metrics" / f"{name}.json"
        if metrics_path.exists():
            try:
                feature_set = json.loads(metrics_path.read_text(encoding="utf-8")).get(
                    "feature_set", "full"
                )
            except json.JSONDecodeError:
                feature_set = "full"
        if feature_set == "past":
            return np.asarray(self.data["features_past"], dtype=np.float32)
        return np.asarray(self.data["features"], dtype=np.float32)

    # ------------------------------------------------------------------
    # predictions
    # ------------------------------------------------------------------
    def predict_proba(self, name: str) -> np.ndarray:
        """Fraud probability for **every** node (cached per model)."""
        self._check_model(name)
        kind = _model_kind(name)

        if kind == "baseline":
            if name not in self._baseline_cache:
                import joblib

                model_path = self.models_dir / f"{name}.joblib"
                model = joblib.load(model_path)
                x = self._feature_matrix(name)
                probs = model.predict_proba(x)[:, 1]
                self._baseline_cache[name] = {
                    "probs": probs,
                    "mtime": model_path.stat().st_mtime,
                }
            return self._baseline_cache[name]["probs"]

        # GNN: one full-graph forward pass, cached until the file changes
        model_path = self.models_dir / f"{name}.pt"
        cached = self._gnn_cache.get(name)
        mtime = model_path.stat().st_mtime
        if cached is None or cached["mtime"] != mtime:
            probs = self._run_gnn(name, model_path)
            self._gnn_cache[name] = {"probs": probs, "mtime": mtime}
        return self._gnn_cache[name]["probs"]

    def _run_gnn(self, name: str, model_path: Path) -> np.ndarray:
        import torch

        from src.models.gcn import GCN
        from src.models.graphsage import GraphSAGE

        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        feature_set = checkpoint.get("feature_set", "full")
        if feature_set == "past":
            x = np.asarray(self.data["features_past"], dtype=np.float32)
        else:
            x = np.asarray(self.data["features"], dtype=np.float32)
        x = _apply_norm(x, checkpoint)
        edge_index = (
            self.data["edge_index_horizon"]
            if self.edge_set == "horizon" and checkpoint.get("edge_set", "horizon") == "horizon"
            else self.data["edge_index"]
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
        with torch.no_grad():
            logits = model(
                torch.from_numpy(np.array(x, dtype=np.float32, copy=True)),
                torch.from_numpy(np.array(edge_index, dtype=np.int64, copy=True)),
            )
            probs = torch.softmax(logits, dim=-1)[:, 1].numpy()
        return probs

    def predict(
        self, name: str, node_indices: list[int], thresholds: dict | None = None
    ) -> list[dict[str, Any]]:
        """Structured prediction records for the given node indices."""
        probs = self.predict_proba(name)
        labels = self.data["labels"]
        times = self.data["time_steps"]
        tx_ids = self.data["tx_ids"]
        records = []
        for idx in node_indices:
            if idx < 0 or idx >= len(probs):
                raise IndexError(f"node index {idx} out of range")
            p = float(probs[idx])
            records.append(
                {
                    "node_idx": int(idx),
                    "tx_id": int(tx_ids[idx]),
                    "time_step": int(times[idx]),
                    "model": name,
                    "fraud_probability": p,
                    "prediction": "illicit" if p >= 0.5 else "licit",
                    "risk_band": risk_band(p, thresholds),
                    "ground_truth": {1: "illicit", 0: "licit", -1: "unknown"}[int(labels[idx])],
                }
            )
        return records

    def predict_single(self, name: str, node_idx: int, thresholds: dict | None = None) -> dict:
        return self.predict(name, [node_idx], thresholds)[0]

    # ------------------------------------------------------------------
    # explanations
    # ------------------------------------------------------------------
    def explain(self, name: str, node_idx: int) -> dict[str, Any]:
        """Return a lightweight explanation payload for one transaction."""
        from src.explainability.explain import explain_prediction

        return explain_prediction(self, name, node_idx)

    # ------------------------------------------------------------------
    # graph context
    # ------------------------------------------------------------------
    def neighborhood(
        self,
        node_idx: int,
        hops: int = 2,
        max_nodes: int = 250,
        model_name: str | None = None,
    ) -> dict:
        """Local subgraph around a node as plain dicts (Plotly-ready).

        ``model_name`` selects which model's fraud probabilities are attached
        to each neighbour. When omitted, the first trained model in
        ``MODEL_ORDER`` is used; if none is available the probabilities are
        simply omitted (``None``).
        """
        import networkx as nx

        from src.data.graph_builder import build_networkx_graph

        if not hasattr(self, "_graph") or self._graph is None:
            self._graph = build_networkx_graph(self.processed_dir, edge_set=self.edge_set)
        graph: nx.DiGraph = self._graph
        if node_idx not in graph:
            raise IndexError(f"node {node_idx} not in graph")

        from src.data.graph_builder import neighborhood as _nb

        nodes = _nb(graph, node_idx, hops=hops, max_nodes=max_nodes)
        sub = graph.subgraph(nodes)
        labels = self.data["labels"]
        times = self.data["time_steps"]
        tx_ids = self.data["tx_ids"]
        probs = None
        chosen = model_name
        if chosen is None:
            chosen = next((m["name"] for m in self.available_models() if m["available"]), None)
        if chosen in MODEL_ORDER:
            try:
                probs = self.predict_proba(chosen)
            except (ModelNotFoundError, FileNotFoundError):
                probs = None

        node_rows = []
        for n in sub.nodes():
            node_rows.append(
                {
                    "id": int(n),
                    "tx_id": int(tx_ids[n]),
                    "label": int(labels[n]),
                    "label_name": {-1: "unknown", 0: "licit", 1: "illicit"}[int(labels[n])],
                    "time_step": int(times[n]),
                    "degree": int(sub.degree(n)),
                    "is_center": n == node_idx,
                    "fraud_probability": float(probs[n]) if probs is not None else None,
                }
            )
        edge_rows = [{"source": int(u), "target": int(v)} for u, v in sub.edges()]
        return {
            "center": int(node_idx),
            "nodes": node_rows,
            "edges": edge_rows,
            "hops": hops,
            "truncated": len(nodes) >= max_nodes,
        }


_default: FraudPredictor | None = None


def get_predictor() -> FraudPredictor:
    """Process-wide singleton (avoids reloading data on every Streamlit rerun)."""
    global _default
    if _default is None:
        _default = FraudPredictor()
    return _default


def measure_inference(
    name: str, predictor: FraudPredictor | None = None, repeats: int = 3
) -> float:
    """Average wall-clock seconds for one full inference pass."""
    pred = predictor or get_predictor()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        pred.predict_proba(name)
        times.append(time.perf_counter() - t0)
    return float(np.mean(times))
