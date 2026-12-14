"""Cached data accessors shared by every Streamlit page.

Everything here is read-only: the app never trains models or rewrites
artefacts. Missing files degrade into empty structures + status flags instead
of exceptions.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import streamlit as st

from src.config import METRICS_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR
from src.training.evaluation import comparison_table, load_all_metrics


@st.cache_data(show_spinner=False)
def load_stats() -> dict[str, Any] | None:
    path = PROCESSED_DIR / "dataset_stats.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_metrics_all() -> dict[str, dict[str, Any]]:
    return load_all_metrics(METRICS_DIR)


@st.cache_data(show_spinner=False)
def load_comparison():
    results = load_metrics_all()
    return comparison_table(results)


@st.cache_data(show_spinner=False)
def load_history(model_name: str) -> dict[str, list] | None:
    path = METRICS_DIR / f"history_{model_name}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_labels() -> np.ndarray:
    return np.load(PROCESSED_DIR / "node_labels.npy")


@st.cache_data(show_spinner=False)
def load_time_steps() -> np.ndarray:
    return np.load(PROCESSED_DIR / "time_steps.npy")


@st.cache_data(show_spinner=False)
def load_tx_ids() -> np.ndarray:
    return np.load(PROCESSED_DIR / "tx_ids.npy")


@st.cache_data(show_spinner=False)
def load_class_distribution() -> dict[str, int]:
    labels = load_labels()
    return {
        "illicit": int((labels == 1).sum()),
        "licit": int((labels == 0).sum()),
        "unknown": int((labels == -1).sum()),
    }


@st.cache_data(show_spinner=False)
def load_temporal_counts() -> dict[str, np.ndarray]:
    labels = load_labels()
    time_steps = load_time_steps()
    steps = np.unique(time_steps)
    out: dict[str, np.ndarray] = {"time_step": steps}
    for key, value in (("illicit", 1), ("licit", 0), ("unknown", -1)):
        out[key] = np.array([int(((time_steps == s) & (labels == value)).sum()) for s in steps])
    return out


def pipeline_status() -> dict[str, bool]:
    """Which pipeline stages have produced artefacts on disk."""
    from src.config import FIGURES_DIR, RAW_DIR

    return {
        "raw_data": (RAW_DIR / "elliptic_txs_features.csv").exists(),
        "processed": (PROCESSED_DIR / "dataset_stats.json").exists(),
        "figures": any(FIGURES_DIR.glob("*.png")),
        "baseline_models": any(MODELS_DIR.glob("*.joblib")),
        "gnn_models": any(MODELS_DIR.glob("*.pt")),
        "metrics": any(
            p.name not in ("comparison.json", "dataset_stats.json")
            for p in METRICS_DIR.glob("*.json")
        ),
        "report": (REPORTS_DIR / "experiment_report.md").exists(),
    }


@st.cache_resource(show_spinner=False)
def get_predictor():
    """Singleton predictor (loads processed arrays once per app session)."""
    from src.inference.predictor import FraudPredictor

    return FraudPredictor()


def model_inventory() -> list[dict[str, Any]]:
    """Model availability with metrics joined in (never raises)."""
    results = load_metrics_all()
    rows = []
    for name in ("logistic_regression", "xgboost", "gcn", "graphsage"):
        kind = "GNN" if name in ("gcn", "graphsage") else "Tabular"
        model_file = MODELS_DIR / (f"{name}.pt" if kind == "GNN" else f"{name}.joblib")
        payload = results.get(name)
        rows.append(
            {
                "model": name,
                "kind": kind,
                "trained": model_file.exists(),
                "has_metrics": payload is not None,
                "payload": payload,
            }
        )
    return rows
