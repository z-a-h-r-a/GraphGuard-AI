"""Traditional tabular baselines: Logistic Regression and XGBoost.

Both models consume only the 164 transaction features - no graph structure, no
message passing. They establish the reference point against which the GNNs are
compared.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import BASELINE_DEFAULTS


def build_logistic_regression(seed: int = BASELINE_DEFAULTS["seed"]) -> Pipeline:
    """Class-balanced logistic regression with standard scaling."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    max_iter=BASELINE_DEFAULTS["lr_max_iter"],
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=seed,
                ),
            ),
        ]
    )


def build_xgboost(
    seed: int = BASELINE_DEFAULTS["seed"],
    n_estimators: int = BASELINE_DEFAULTS["xgb_n_estimators"],
    max_depth: int = BASELINE_DEFAULTS["xgb_max_depth"],
    learning_rate: float = BASELINE_DEFAULTS["xgb_learning_rate"],
    scale_pos_weight: float | None = None,
) -> Any:
    """XGBoost binary classifier with optional imbalance compensation."""
    from xgboost import XGBClassifier

    params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "tree_method": "hist",
        "random_state": seed,
        "n_jobs": -1,
        "verbosity": 0,
    }
    if scale_pos_weight is not None:
        params["scale_pos_weight"] = scale_pos_weight
    return XGBClassifier(**params)


def positive_class_weight(labels: np.ndarray) -> float:
    """n_negative / n_positive for imbalance compensation."""
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0:
        return 1.0
    return negatives / positives
