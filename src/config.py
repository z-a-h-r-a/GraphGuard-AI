"""Central configuration for GraphGuard AI.

All paths, seeds, temporal split boundaries and risk thresholds live here so
that every pipeline stage (preprocessing, training, evaluation, Streamlit app)
shares a single source of truth.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORTS_DIR = OUTPUTS_DIR / "reports"
METRICS_DIR = OUTPUTS_DIR / "metrics"

for _dir in (
    RAW_DIR,
    PROCESSED_DIR,
    MODELS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    METRICS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Dataset file names (Elliptic Bitcoin Transaction Dataset)
# --------------------------------------------------------------------------
FEATURES_FILE = "elliptic_txs_features.csv"
CLASSES_FILE = "elliptic_txs_classes.csv"
EDGES_FILE = "elliptic_txs_edgelist.csv"

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42

# --------------------------------------------------------------------------
# Temporal split (time steps, inclusive).
#
# The Elliptic dataset provides 49 time steps. Labels are present in every
# time step (verified by `make preprocess`, see outputs/metrics/dataset_stats.json
# via data/processed/dataset_stats.json). The split is time-aware: no random
# shuffling across time, therefore no future-to-past label leakage.
#
# Default split (documented in docs/methodology.md):
#   train = time steps 1..34   (~64% of labelled nodes)
#   val   = time steps 35..41  (~17%)
#   test  = time steps 42..49  (~19%, the most recent period)
#
# Rationale: the test period is the latest chunk of time, so it mimics
# deploying the model on future transactions. All labelled nodes are used.
# --------------------------------------------------------------------------
TRAIN_TIME_MAX = 34
VAL_TIME_MIN = 35
VAL_TIME_MAX = 41
TEST_TIME_MIN = 42
TEST_TIME_MAX = 49

# Edges whose endpoints are all after this time step are dropped when the
# graph is built with the "horizon" edge set (prevents future-structure
# leakage when the test period ends before the final time step).
LABEL_HORIZON = TEST_TIME_MAX

# --------------------------------------------------------------------------
# Label encoding:  0 = licit, 1 = illicit, -1 = unknown
# --------------------------------------------------------------------------
ILICIT_LABEL = 1
LICIT_LABEL = 0
UNKNOWN_LABEL = -1

# --------------------------------------------------------------------------
# Model training defaults (overridable from CLI flags)
# --------------------------------------------------------------------------
TRAINING_DEFAULTS = {
    "seed": SEED,
    "lr": 1e-3,
    "weight_decay": 5e-4,
    "epochs": 200,
    "patience": 25,
    "batch_size": 0,  # 0 = full-batch training
    "hidden_channels": 64,
    "num_layers": 2,
    "dropout": 0.5,
}

BASELINE_DEFAULTS = {
    "seed": SEED,
    "xgb_n_estimators": 300,
    "xgb_max_depth": 6,
    "xgb_learning_rate": 0.1,
    "lr_max_iter": 2000,
}

# --------------------------------------------------------------------------
# Risk thresholds (fraud probability -> risk band)
# Used by the Streamlit Fraud Detection page. Documented in docs/methodology.md.
# --------------------------------------------------------------------------
RISK_THRESHOLDS = {
    "medium": 0.30,  # p >= 0.30 -> medium risk
    "high": 0.60,  # p >= 0.60 -> high risk
}

# --------------------------------------------------------------------------
# Application limits
# --------------------------------------------------------------------------
MAX_EXPLORER_NODES = 250  # hard cap on rendered subgraph size
DEFAULT_NEIGHBORHOOD_HOPS = 2


def ensure_dirs() -> None:
    """Re-create every project directory (idempotent)."""
    for directory in (
        RAW_DIR,
        PROCESSED_DIR,
        MODELS_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
        METRICS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
