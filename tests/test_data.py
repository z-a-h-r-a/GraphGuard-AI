"""Tests for the preprocessing layer (pure functions + tiny fixture I/O)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    PAST_FEATURE_NAMES,
    build_edge_index,
    encode_labels,
    feature_columns,
    impute_missing,
    load_processed,
    make_temporal_masks,
)


def test_feature_columns_headerless_elliptic_width():
    names = feature_columns(167)
    assert len(names) == 167
    assert names[0] == "txId"
    assert names[1] == "time_step"
    assert names[2] == "local_01"
    assert names[-1] == "agg_72"


def test_feature_columns_rejects_too_narrow():
    with pytest.raises(ValueError):
        feature_columns(10)


def test_past_feature_names_cover_58_columns():
    assert len(PAST_FEATURE_NAMES) == 58
    assert PAST_FEATURE_NAMES[0] == "time_step"
    assert PAST_FEATURE_NAMES[1] == "local_01"
    assert PAST_FEATURE_NAMES[-1] == "agg_36"


def test_encode_labels_maps_elliptic_classes():
    raw = pd.Series(["1", "2", "unknown", "1.0", "2.0", " "])
    encoded = encode_labels(raw)
    assert encoded.tolist() == [1, 0, -1, 1, 0, -1]


def test_make_temporal_masks_never_mix_time_periods():
    time_steps = np.array([1, 34, 35, 41, 42, 49, 10, 45])
    labels = np.array([0, 1, 1, 0, 1, 0, -1, -1])
    masks = make_temporal_masks(time_steps, labels)

    train, val, test = masks["train"], masks["val"], masks["test"]
    assert set(np.where(train)[0]) == {0, 1}
    assert set(np.where(val)[0]) == {2, 3}
    assert set(np.where(test)[0]) == {4, 5}
    # unknown labels never enter any split
    assert not (train | val | test)[6:8].any()
    # splits are disjoint
    assert not (train & val).any() and not (train & test).any() and not (val & test).any()


def test_impute_missing_uses_train_medians_only():
    features = np.array([[1.0, np.nan], [3.0, 10.0], [np.nan, 30.0], [5.0, 40.0]], dtype=np.float32)
    train = np.array([True, True, False, False])
    filled, medians, n_missing = impute_missing(features, train)

    assert n_missing == 2
    assert not np.isnan(filled).any()
    assert medians[0] == 2.0  # median of train rows [1, 3]
    assert medians[1] == 10.0
    # held-out row uses train-fitted median, not its own column stats
    assert filled[2, 0] == 2.0


def test_build_edge_index_preserves_direction_and_drops_unknown():
    edges = pd.DataFrame({"txId1": [10, 20, 999], "txId2": [20, 30, 10]})
    tx_to_idx = {10: 0, 20: 1, 30: 2}
    edge_index = build_edge_index(edges, tx_to_idx, n_nodes=3)

    assert edge_index.shape == (2, 2)
    assert edge_index[:, 0].tolist() == [0, 1]  # 10 -> 20
    assert edge_index[:, 1].tolist() == [1, 2]  # 20 -> 30
    assert edge_index.max() < 3


def test_load_processed_roundtrip_on_tiny_fixture(tiny_processed_dir):
    data = load_processed(tiny_processed_dir, feature_set="full")

    assert data["features"].shape == (48, 166)
    assert data["labels"].shape == (48,)
    assert data["edge_index"].shape[0] == 2
    assert set(data["masks"]) == {"train", "val", "test"}
    assert data["masks"]["train"].sum() > 0
    assert data["masks"]["val"].sum() > 0
    assert data["masks"]["test"].sum() > 0
    assert len(data["feature_names"]) == 166


def test_load_processed_past_feature_set(tiny_processed_dir):
    data = load_processed(tiny_processed_dir, feature_set="past")

    assert data["feature_set"] == "past"
    assert data["features"].shape == (48, 58)
    assert len(data["feature_names"]) == 58


def test_load_processed_rejects_unknown_feature_set(tiny_processed_dir):
    with pytest.raises(ValueError):
        load_processed(tiny_processed_dir, feature_set="everything")
