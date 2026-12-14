"""Train the tabular baselines (Logistic Regression + XGBoost).

Usage:
    python -m src.training.train_baseline
    python -m src.training.train_baseline --model xgboost --tune

Both models see only the 164 transaction features (no graph structure).
The split is time-aware (see src/config.py) so that no future labels leak
into training.
"""

from __future__ import annotations

import argparse
import sys

import joblib
import numpy as np

from src.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    SEED,
)
from src.data.preprocessing import load_processed
from src.models.baseline import (
    build_logistic_regression,
    build_xgboost,
    positive_class_weight,
)
from src.training.evaluation import (
    Timer,
    compute_metrics,
    save_metrics,
)

XGB_TUNING_GRID = [
    {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.1},
    {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1},
    {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05},
    {"n_estimators": 300, "max_depth": 8, "learning_rate": 0.1},
]


def _as_array(features) -> np.ndarray:
    return np.asarray(features, dtype=np.float32)


def train_one(
    name: str,
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    feature_set: str = "full",
) -> dict:
    """Fit a model, evaluate on the test period and persist artefacts."""
    with Timer() as train_timer:
        model.fit(x_train, y_train)
    train_time = train_timer.elapsed

    with Timer() as infer_timer:
        val_prob = model.predict_proba(x_val)[:, 1]
        test_prob = model.predict_proba(x_test)[:, 1]
    # One inference call over val+test: the raw total goes to
    # `inference_time_s`, the per-sample rate is scaled to "seconds per
    # 1 000 predictions" so it is directly comparable with the GNN timings.
    inference_total = infer_timer.elapsed
    inference_per_sample = inference_total / max(len(x_val) + len(x_test), 1)

    test_metrics = compute_metrics(y_test, test_prob)
    val_metrics = compute_metrics(y_val, val_prob)

    joblib.dump(model, MODELS_DIR / f"{name}.joblib")

    payload = {
        "model": name,
        "kind": "baseline",
        "feature_set": feature_set,
        "metrics": test_metrics,
        "val_metrics": val_metrics,
        "train_time_s": round(train_time, 3),
        "inference_time_s_per_1k": round(inference_per_sample * 1000, 4),
        "inference_time_s": round(inference_total, 6),
        "split": {
            "train_n": len(y_train),
            "val_n": len(y_val),
            "test_n": len(y_test),
        },
        "y_true": y_test.tolist(),
        "y_prob": [round(float(p), 6) for p in test_prob],
        "seed": SEED,
    }
    save_metrics(payload, name)
    return payload


def tune_xgboost(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> dict:
    """Tiny grid search on validation PR-AUC (computationally cheap)."""
    from sklearn.metrics import average_precision_score

    best_params: dict = {}
    best_score = -1.0
    pos_weight = positive_class_weight(y_train)
    for params in XGB_TUNING_GRID:
        model = build_xgboost(seed=seed, scale_pos_weight=pos_weight, **params)
        model.fit(x_train, y_train)
        prob = model.predict_proba(x_val)[:, 1]
        score = average_precision_score(y_val, prob)
        print(
            f"  tune {params} -> val PR-AUC {score:.4f}",
        )
        if score > best_score:
            best_score = score
            best_params = params
    print(f"[baseline] best xgboost params: {best_params} (val PR-AUC {best_score:.4f})")
    return best_params


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train tabular baselines.")
    parser.add_argument("--model", choices=["logistic", "xgboost", "both"], default="both")
    parser.add_argument("--tune", action="store_true", help="small XGBoost grid search")
    parser.add_argument(
        "--feature-set",
        choices=["full", "past"],
        default="full",
        help="full = all 166 features, past = leakage-reduced subset",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    np.random.seed(args.seed)
    data = load_processed(PROCESSED_DIR, feature_set=args.feature_set)
    suffix = "" if args.feature_set == "full" else "_past"
    x = _as_array(data["features"])
    labels = data["labels"]
    masks = data["masks"]

    y_train = labels[masks["train"]].astype(int)
    y_val = labels[masks["val"]].astype(int)
    y_test = labels[masks["test"]].astype(int)

    x_train, x_val, x_test = x[masks["train"]], x[masks["val"]], x[masks["test"]]
    print(
        f"[baseline] feature_set={args.feature_set} ({x.shape[1]} features) "
        f"train={len(y_train)} val={len(y_val)} test={len(y_test)} "
        f"(illicit rate train={y_train.mean():.3f} test={y_test.mean():.3f})"
    )

    if args.model in ("logistic", "both"):
        print("[baseline] training Logistic Regression ...")
        lr = build_logistic_regression(seed=args.seed)
        train_one(
            f"logistic_regression{suffix}",
            lr,
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            y_test,
            feature_set=args.feature_set,
        )
        print("[baseline] logistic regression done.")

    if args.model in ("xgboost", "both"):
        best_params = {}
        if args.tune:
            print("[baseline] tuning XGBoost ...")
            best_params = tune_xgboost(x_train, y_train, x_val, y_val, args.seed)
        pos_weight = positive_class_weight(y_train)
        print("[baseline] training XGBoost ...")
        xgb = build_xgboost(seed=args.seed, scale_pos_weight=pos_weight, **best_params)
        payload = train_one(
            f"xgboost{suffix}",
            xgb,
            x_train,
            y_train,
            x_val,
            y_val,
            x_test,
            y_test,
            feature_set=args.feature_set,
        )
        payload["hyperparameters"] = {
            **best_params,
            "scale_pos_weight": round(pos_weight, 3),
        }
        save_metrics(payload, f"xgboost{suffix}")
        print("[baseline] xgboost done.")

    print("[baseline] artefacts written to", MODELS_DIR, "and outputs/metrics/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
