"""Preprocessing pipeline for the Elliptic Bitcoin Transaction Dataset.

Loads the three raw CSVs, encodes labels, imputes missing values, builds a
time-aware train/validation/test split and writes compact artefacts to
``data/processed/``:

    node_features.npy   float32 [N, F]
    node_labels.npy     int8    [N]      (1 = illicit, 0 = licit, -1 = unknown)
    time_steps.npy      int16   [N]
    tx_ids.npy          int64   [N]
    edge_index.npy      int64   [2, E]   (directed, PyG convention)
    masks.npz           boolean train / val / test masks
    features.parquet    txId + time_step + label + all features (for the app)
    dataset_stats.json  measured statistics (never hardcoded)
    feature_names.json  column names

Missing-value policy
--------------------
The Elliptic local features can contain missing entries. Missing values are
imputed with the **median computed on the training period only**, so no
information from validation/test periods leaks into the imputation statistic.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CLASSES_FILE,
    EDGES_FILE,
    FEATURES_FILE,
    LABEL_HORIZON,
    PROCESSED_DIR,
    RAW_DIR,
    SEED,
    TEST_TIME_MAX,
    TEST_TIME_MIN,
    TRAIN_TIME_MAX,
    VAL_TIME_MAX,
    VAL_TIME_MIN,
)

ILICIT = 1
LICIT = 0
UNKNOWN = -1

# Column layout of the Kaggle features CSV (verified empirically, 167 columns):
#   col 0        txId
#   col 1        time_step  (= feature f1, counted among the "local" features)
#   cols 2..94   93 local transaction features (f2..f94)
#   cols 95..166 72 aggregated one-hop neighbourhood features (f95..f166)
# Kaggle documents 166 features per node = 94 local (incl. time step) + 72 agg.
LOCAL_FEATURE_COUNT = 93
AGG_FEATURE_COUNT = 72

# Leakage-reduced feature set (see Kaggle "Known issues" update of 9 Dec 2026
# and Safar et al., FSI:DI 2026): f23..f94 summarise address history computed
# at dataset-construction time (2019) and f131..f166 describe transactions that
# spend this transaction's outputs later. Both use information unavailable in
# real time. The "past" set keeps only f1..f22 (transaction-scoped) and
# f95..f130 (predecessor aggregates).
PAST_FEATURE_NAMES = (
    ["time_step"]
    + [f"local_{i:02d}" for i in range(1, 22)]  # f2..f22
    + [f"agg_{i:02d}" for i in range(1, 37)]  # f95..f130
)


def feature_columns(n_total: int) -> list[str]:
    """Return canonical column names for the headerless features CSV."""
    if n_total < 3:
        raise ValueError(f"Features CSV must have >= 3 columns, got {n_total}.")
    agg_count = n_total - 2 - LOCAL_FEATURE_COUNT
    if agg_count < 0:
        raise ValueError(
            f"Unexpected features CSV width {n_total}: expected at least "
            f"{2 + LOCAL_FEATURE_COUNT} columns."
        )
    names = ["txId", "time_step"]
    names += [f"local_{i:02d}" for i in range(1, LOCAL_FEATURE_COUNT + 1)]
    names += [f"agg_{i:02d}" for i in range(1, agg_count + 1)]
    return names


def load_raw(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the three raw Elliptic CSVs."""
    features_path = raw_dir / FEATURES_FILE
    classes_path = raw_dir / CLASSES_FILE
    edges_path = raw_dir / EDGES_FILE
    for path in (features_path, classes_path, edges_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}. Run `make download-data` first.")

    header_probe = pd.read_csv(features_path, nrows=0, header=None)
    names = feature_columns(header_probe.shape[1])
    features = pd.read_csv(features_path, header=None, names=names)
    classes = pd.read_csv(classes_path)
    edges = pd.read_csv(edges_path)
    return features, classes, edges


def encode_labels(raw_classes: pd.Series) -> np.ndarray:
    """Map Elliptic class strings to ints: 1=illicit, 0=licit, -1=unknown."""
    mapping = {"1": ILICIT, "2": LICIT, "1.0": ILICIT, "2.0": LICIT}
    encoded = raw_classes.astype(str).str.strip().map(mapping)
    return encoded.fillna(UNKNOWN).astype(np.int8).to_numpy()


def make_temporal_masks(time_steps: np.ndarray, labels: np.ndarray) -> dict[str, np.ndarray]:
    """Create boolean train/val/test masks that never mix time periods.

    train: time <= TRAIN_TIME_MAX and labelled
    val  : VAL_TIME_MIN..VAL_TIME_MAX and labelled
    test : TEST_TIME_MIN..TEST_TIME_MAX and labelled
    """
    labelled = labels != UNKNOWN
    train = (time_steps <= TRAIN_TIME_MAX) & labelled
    val = (time_steps >= VAL_TIME_MIN) & (time_steps <= VAL_TIME_MAX) & labelled
    test = (time_steps >= TEST_TIME_MIN) & (time_steps <= TEST_TIME_MAX) & labelled
    return {
        "train": train.astype(bool),
        "val": val.astype(bool),
        "test": test.astype(bool),
    }


def impute_missing(
    features: np.ndarray, train_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    """Median-impute NaNs using statistics fit on the training period only."""
    medians = np.nanmedian(features[train_mask], axis=0)
    medians = np.where(np.isnan(medians), 0.0, medians)
    n_missing = int(np.isnan(features).sum())
    filled = np.where(np.isnan(features), medians[np.newaxis, :], features)
    return filled.astype(np.float32), medians.astype(np.float32), n_missing


def build_edge_index(edges: pd.DataFrame, tx_to_idx: dict[int, int], n_nodes: int) -> np.ndarray:
    """Convert the raw edgelist to a [2, E] int64 array (PyG convention).

    Edges referencing transactions absent from the features file are dropped.
    Direction is preserved: ``txId1 -> txId2`` means value flowed from txId1 to
    txId2.
    """
    src = edges["txId1"].map(tx_to_idx)
    dst = edges["txId2"].map(tx_to_idx)
    valid = src.notna() & dst.notna()
    src_arr = src[valid].to_numpy(dtype=np.int64)
    dst_arr = dst[valid].to_numpy(dtype=np.int64)
    edge_index = np.vstack([src_arr, dst_arr])
    assert edge_index.size == 0 or edge_index.max() < n_nodes
    return edge_index


def preprocess(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    seed: int = SEED,
) -> dict:
    """Run the full preprocessing pipeline and persist processed artefacts."""
    np.random.seed(seed)
    processed_dir.mkdir(parents=True, exist_ok=True)

    features_df, classes_df, edges_df = load_raw(raw_dir)

    # --- alignment -------------------------------------------------------
    features_df = features_df.drop_duplicates(subset="txId").reset_index(drop=True)
    classes_df = classes_df.drop_duplicates(subset="txId").reset_index(drop=True)

    merged = features_df.merge(classes_df, on="txId", how="left")
    merged["class"] = merged["class"].fillna("unknown")

    tx_ids = merged["txId"].to_numpy(dtype=np.int64)
    time_steps = merged["time_step"].to_numpy(dtype=np.int16)
    labels = encode_labels(merged["class"])
    tx_to_idx = {int(tx): i for i, tx in enumerate(tx_ids)}
    n_nodes = len(tx_ids)

    feature_cols = [c for c in merged.columns if c not in ("txId", "class")]
    missing_past = [c for c in PAST_FEATURE_NAMES if c not in feature_cols]
    if missing_past:
        raise ValueError(f"Past feature set references missing columns: {missing_past}")
    raw_features = merged[feature_cols].apply(pd.to_numeric, errors="coerce")
    raw_features = raw_features.to_numpy(dtype=np.float64)

    masks = make_temporal_masks(time_steps, labels)
    features, medians, n_missing = impute_missing(raw_features, masks["train"])

    past_idx = [feature_cols.index(c) for c in PAST_FEATURE_NAMES]
    features_past = features[:, past_idx]
    medians_past = medians[past_idx]

    edge_index = build_edge_index(edges_df, tx_to_idx, n_nodes)

    # optional: drop edges whose endpoints are all after the label horizon
    node_time = time_steps
    keep = (node_time[edge_index[0]] <= LABEL_HORIZON) & (node_time[edge_index[1]] <= LABEL_HORIZON)
    edge_index_horizon = edge_index[:, keep]

    # --- persist ---------------------------------------------------------
    np.save(processed_dir / "node_features.npy", features)
    np.save(processed_dir / "node_features_full.npy", features)
    np.save(processed_dir / "node_features_past.npy", features_past)
    np.save(processed_dir / "node_labels.npy", labels)
    np.save(processed_dir / "time_steps.npy", time_steps)
    np.save(processed_dir / "tx_ids.npy", tx_ids)
    np.save(processed_dir / "edge_index.npy", edge_index)
    np.save(processed_dir / "edge_index_horizon.npy", edge_index_horizon)
    np.save(processed_dir / "impute_medians.npy", medians)
    np.save(processed_dir / "impute_medians_past.npy", medians_past)
    np.savez(
        processed_dir / "masks.npz",
        train=masks["train"],
        val=masks["val"],
        test=masks["test"],
    )

    table = merged[["txId", "class", *feature_cols]].copy()
    table.insert(0, "node_idx", np.arange(n_nodes, dtype=np.int64))
    table.to_parquet(processed_dir / "features.parquet", index=False)

    (processed_dir / "feature_names.json").write_text(
        json.dumps(feature_cols, indent=2), encoding="utf-8"
    )
    (processed_dir / "feature_names_past.json").write_text(
        json.dumps(PAST_FEATURE_NAMES, indent=2), encoding="utf-8"
    )

    # --- measured statistics --------------------------------------------
    labelled = labels != UNKNOWN
    split_stats = {}
    for name, mask in masks.items():
        split_stats[name] = {
            "nodes": int(mask.sum()),
            "illicit": int(((labels == ILICIT) & mask).sum()),
            "licit": int(((labels == LICIT) & mask).sum()),
            "time_min": int(time_steps[mask].min()) if mask.any() else None,
            "time_max": int(time_steps[mask].max()) if mask.any() else None,
        }

    labelled_times = time_steps[labelled]
    stats = {
        "source": "Elliptic Bitcoin Transaction Dataset",
        "n_nodes": int(n_nodes),
        "n_edges": int(edge_index.shape[1]),
        "n_edges_within_label_horizon": int(edge_index_horizon.shape[1]),
        "n_features": int(features.shape[1]),
        "n_features_past_only": int(features_past.shape[1]),
        "n_local_features": LOCAL_FEATURE_COUNT,
        "n_aggregated_features": int(features.shape[1] - 1 - LOCAL_FEATURE_COUNT),
        "feature_sets": {
            "full": "all 166 features (upper bound - see Kaggle known issues)",
            "past": "f1..f22 + f95..f130 only (no future-derived features)",
        },
        "n_time_steps": int(time_steps.max()),
        "n_labelled": int(labelled.sum()),
        "n_illicit": int((labels == ILICIT).sum()),
        "n_licit": int((labels == LICIT).sum()),
        "n_unknown": int((labels == UNKNOWN).sum()),
        "illicit_share_of_labelled": float((labels == ILICIT).sum() / max(labelled.sum(), 1)),
        "labelled_time_min": int(labelled_times.min()),
        "labelled_time_max": int(labelled_times.max()),
        "missing_feature_values": n_missing,
        "splits": split_stats,
        "split_definition": {
            "train": f"time_step <= {TRAIN_TIME_MAX}",
            "val": f"{VAL_TIME_MIN} <= time_step <= {VAL_TIME_MAX}",
            "test": f"{TEST_TIME_MIN} <= time_step <= {TEST_TIME_MAX}",
        },
        "label_horizon": LABEL_HORIZON,
        "seed": seed,
    }
    (processed_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def load_processed(processed_dir: Path = PROCESSED_DIR, feature_set: str = "full") -> dict:
    """Load processed artefacts back into memory (features as memmap).

    ``feature_set`` selects the feature matrix:
      * ``"full"``  - all 166 features (literature-comparable, upper bound)
      * ``"past"``  - leakage-reduced 58-feature set
    """
    if feature_set not in ("full", "past"):
        raise ValueError("feature_set must be 'full' or 'past'")
    masks = np.load(processed_dir / "masks.npz")
    feature_file = "node_features_full.npy" if feature_set == "full" else "node_features_past.npy"
    names_file = "feature_names.json" if feature_set == "full" else "feature_names_past.json"
    return {
        "feature_set": feature_set,
        "features": np.load(processed_dir / feature_file, mmap_mode="r"),
        "labels": np.load(processed_dir / "node_labels.npy"),
        "time_steps": np.load(processed_dir / "time_steps.npy"),
        "tx_ids": np.load(processed_dir / "tx_ids.npy"),
        "edge_index": np.load(processed_dir / "edge_index.npy"),
        "edge_index_horizon": np.load(processed_dir / "edge_index_horizon.npy"),
        "masks": {k: masks[k] for k in masks.files},
        "feature_names": json.loads((processed_dir / names_file).read_text(encoding="utf-8")),
        "stats": json.loads((processed_dir / "dataset_stats.json").read_text(encoding="utf-8")),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Preprocess the Elliptic dataset.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    stats = preprocess(args.raw_dir, args.processed_dir, args.seed)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
