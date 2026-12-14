"""Shared fixtures: a tiny synthetic processed dataset (no real download needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _build_tiny_dataset(processed_dir: Path) -> dict:
    """Write processed artefacts for 48 nodes spanning time steps 1..48."""
    n = 48
    rng = np.random.default_rng(42)

    time_steps = np.arange(1, n + 1, dtype=np.int64)
    labels = np.full(n, -1, dtype=np.int8)
    for i in range(n):
        if i % 7 == 0:
            labels[i] = -1
        else:
            labels[i] = 1 if i % 3 == 0 else 0
    tx_ids = 1_000_000 + rng.integers(0, 999_999, size=n)

    features_full = rng.normal(size=(n, 166)).astype(np.float32)
    features_past = rng.normal(size=(n, 58)).astype(np.float32)

    src = np.arange(0, n - 1, dtype=np.int64)
    dst = np.arange(1, n, dtype=np.int64)
    # 8 deterministic extra edges (no self-loops, no chain duplicates)
    extra_src = np.array([0, 47, 5, 30, 10, 40, 2, 20], dtype=np.int64)
    extra_dst = np.array([47, 0, 30, 5, 40, 10, 20, 2], dtype=np.int64)
    edge_index = np.vstack(
        [
            np.concatenate([src, extra_src]),
            np.concatenate([dst, extra_dst]),
        ]
    ).astype(np.int64)

    labelled = labels != -1
    masks = {
        "train": (time_steps <= 34) & labelled,
        "val": (time_steps >= 35) & (time_steps <= 41) & labelled,
        "test": (time_steps >= 42) & labelled,
    }

    processed_dir.mkdir(parents=True, exist_ok=True)
    np.save(processed_dir / "node_features_full.npy", features_full)
    np.save(processed_dir / "node_features_past.npy", features_past)
    np.save(processed_dir / "node_labels.npy", labels)
    np.save(processed_dir / "time_steps.npy", time_steps)
    np.save(processed_dir / "tx_ids.npy", tx_ids)
    np.save(processed_dir / "edge_index.npy", edge_index)
    np.save(processed_dir / "edge_index_horizon.npy", edge_index)
    np.savez(processed_dir / "masks.npz", **masks)

    feature_names = ["time_step"] + [f"f{i}" for i in range(2, 167)]
    feature_names_past = (
        ["time_step"] + [f"f{i}" for i in range(2, 23)] + [f"f{i}" for i in range(95, 131)]
    )
    (processed_dir / "feature_names.json").write_text(json.dumps(feature_names), encoding="utf-8")
    (processed_dir / "feature_names_past.json").write_text(
        json.dumps(feature_names_past), encoding="utf-8"
    )

    stats = {
        "source": "synthetic-test-fixture",
        "n_nodes": n,
        "n_edges": int(edge_index.shape[1]),
        "n_features": 166,
        "n_features_past_only": 58,
        "n_time_steps": int(time_steps.max()),
        "n_labelled": int(labelled.sum()),
        "n_illicit": int((labels == 1).sum()),
        "n_licit": int((labels == 0).sum()),
        "n_unknown": int((labels == -1).sum()),
        "illicit_share_of_labelled": float((labels == 1).sum() / max(labelled.sum(), 1)),
        "missing_feature_values": 0,
        "splits": {
            key: {
                "nodes": int(mask.sum()),
                "illicit": int(((labels == 1) & mask).sum()),
                "licit": int(((labels == 0) & mask).sum()),
                "time_min": int(time_steps[mask].min()) if mask.any() else 0,
                "time_max": int(time_steps[mask].max()) if mask.any() else 0,
            }
            for key, mask in masks.items()
        },
        "seed": 42,
    }
    (processed_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return {
        "processed_dir": processed_dir,
        "n": n,
        "time_steps": time_steps,
        "labels": labels,
        "tx_ids": tx_ids,
        "edge_index": edge_index,
        "masks": masks,
        "stats": stats,
    }


@pytest.fixture()
def tiny_dataset(tmp_path: Path) -> dict:
    processed = tmp_path / "processed"
    return _build_tiny_dataset(processed)


@pytest.fixture()
def tiny_processed_dir(tiny_dataset) -> Path:
    return tiny_dataset["processed_dir"]
