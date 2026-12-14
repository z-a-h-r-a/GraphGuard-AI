"""Metric computation, model comparison and report generation.

Because the Elliptic dataset is heavily imbalanced (~2% illicit among labelled
transactions), PR-AUC, precision, recall and F1 are the primary metrics.
Accuracy is reported for completeness but never used as the selection
criterion.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    FIGURES_DIR,
    METRICS_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    TEST_TIME_MAX,
    TEST_TIME_MIN,
    TRAIN_TIME_MAX,
    VAL_TIME_MAX,
    VAL_TIME_MIN,
)

plt.rcParams.update(
    {
        "figure.facecolor": "#0b1220",
        "axes.facecolor": "#0f172a",
        "axes.edgecolor": "#334155",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "axes.grid": True,
        "grid.color": "#1e293b",
        "font.size": 10,
        "figure.dpi": 130,
    }
)

MODEL_COLORS = {
    "logistic_regression": "#94a3b8",
    "xgboost": "#f59e0b",
    "gcn": "#a78bfa",
    "graphsage": "#22d3ee",
}


class Timer:
    """Context manager measuring wall-clock seconds."""

    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        self.elapsed = 0.0
        return self

    def __exit__(self, *exc: Any) -> None:
        self.elapsed = time.perf_counter() - self.start


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, Any]:
    """Compute the full metric suite for binary fraud detection."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if len(np.unique(y_true)) < 2:
        raise ValueError("y_true must contain both classes to compute AUC metrics")

    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n_samples": len(y_true),
        "n_positive": int(y_true.sum()),
        "positive_rate": float(y_true.mean()),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def save_metrics(payload: dict[str, Any], name: str, out_dir: Path = METRICS_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_all_metrics(out_dir: Path = METRICS_DIR) -> dict[str, dict[str, Any]]:
    """Load every ``*.json`` metrics file (model name -> payload)."""
    results: dict[str, dict[str, Any]] = {}
    if not out_dir.exists():
        return results
    for path in sorted(out_dir.glob("*.json")):
        if path.name in ("dataset_stats.json", "comparison.json"):
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "metrics" in payload:
            results[path.stem] = payload
    return results


def comparison_table(results: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Build the model comparison table sorted by PR-AUC (descending)."""
    rows = []
    for name, payload in results.items():
        m = payload.get("metrics", {})
        rows.append(
            {
                "model": name,
                "accuracy": m.get("accuracy"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "f1": m.get("f1"),
                "roc_auc": m.get("roc_auc"),
                "pr_auc": m.get("pr_auc"),
                "train_time_s": payload.get("train_time_s"),
                "inference_time_s": payload.get("inference_time_s"),
                "inference_time_s_per_1k": payload.get("inference_time_s_per_1k"),
                "n_samples": m.get("n_samples"),
            }
        )
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame = frame.sort_values("pr_auc", ascending=False).reset_index(drop=True)
    return frame


def _positive_scores(results: dict[str, dict[str, Any]]) -> dict[str, tuple]:
    """Return (y_true, y_prob) arrays stored alongside each metric payload."""
    out = {}
    for name, payload in results.items():
        if "y_true" in payload and "y_prob" in payload:
            out[name] = (
                np.asarray(payload["y_true"]),
                np.asarray(payload["y_prob"]),
            )
    return out


def plot_roc_curves(results: dict[str, dict[str, Any]], out_dir: Path = FIGURES_DIR) -> Path | None:
    scores = _positive_scores(results)
    if not scores:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, (y_true, y_prob) in scores.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(
            fpr,
            tpr,
            label=f"{name} (AUC={auc:.3f})",
            color=MODEL_COLORS.get(name, "#e2e8f0"),
            lw=2,
        )
    ax.plot([0, 1], [0, 1], "--", color="#475569", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves - test period")
    ax.legend(frameon=False, fontsize=9)
    path = out_dir / "roc_curves.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def plot_pr_curves(results: dict[str, dict[str, Any]], out_dir: Path = FIGURES_DIR) -> Path | None:
    scores = _positive_scores(results)
    if not scores:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for name, (y_true, y_prob) in scores.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(
            recall,
            precision,
            label=f"{name} (AP={ap:.3f})",
            color=MODEL_COLORS.get(name, "#e2e8f0"),
            lw=2,
        )
    baseline = float(np.mean([yt == 1 for yt, _ in scores.values()]))
    ax.axhline(baseline, color="#475569", ls="--", lw=1, label="baseline")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves - test period")
    ax.legend(frameon=False, fontsize=9)
    path = out_dir / "pr_curves.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def plot_confusion_matrices(
    results: dict[str, dict[str, Any]], out_dir: Path = FIGURES_DIR
) -> Path | None:
    usable = {
        n: p["metrics"]["confusion_matrix"]
        for n, p in results.items()
        if "confusion_matrix" in p.get("metrics", {})
    }
    if not usable:
        return None
    n = len(usable)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, cm) in zip(axes, usable.items()):
        matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:,}", ha="center", va="center", color="#e2e8f0")
        ax.set_xticks([0, 1], ["pred licit", "pred illicit"])
        ax.set_yticks([0, 1], ["true licit", "true illicit"])
        ax.set_title(name, fontsize=10)
    fig.suptitle("Confusion matrices - test period", y=1.02)
    path = out_dir / "confusion_matrices.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def plot_comparison(results: dict[str, dict[str, Any]], out_dir: Path = FIGURES_DIR) -> Path | None:
    table = comparison_table(results)
    if table.empty:
        return None
    metrics_to_plot = ["pr_auc", "roc_auc", "f1", "precision", "recall"]
    x = np.arange(len(table))
    width = 0.15
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, metric in enumerate(metrics_to_plot):
        ax.bar(
            x + (i - 2) * width,
            table[metric],
            width,
            label=metric,
            alpha=0.9,
        )
    ax.set_xticks(x, table["model"], rotation=15)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("Model performance comparison - test period")
    ax.legend(frameon=False, ncol=5, fontsize=9)
    path = out_dir / "model_comparison.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def plot_training_curves(
    curves: dict[str, dict[str, list]], out_dir: Path = FIGURES_DIR
) -> Path | None:
    """Plot train/val loss (and val PR-AUC when available) per GNN."""
    if not curves:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, history in curves.items():
        color = MODEL_COLORS.get(name, "#e2e8f0")
        axes[0].plot(history.get("train_loss", []), label=f"{name} train", color=color)
        axes[0].plot(
            history.get("val_loss", []),
            label=f"{name} val",
            color=color,
            ls="--",
        )
        if "val_pr_auc" in history:
            axes[1].plot(history["val_pr_auc"], label=name, color=color)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Training / validation loss")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("val PR-AUC")
    axes[1].set_title("Validation PR-AUC (early-stopping metric)")
    axes[1].legend(frameon=False, fontsize=8)
    path = out_dir / "training_curves.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


def _fmt_int(value: Any) -> str:
    """Format an int-like value with thousands separators, else fall back to str."""
    if isinstance(value, bool) or value is None:
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return f"{int(value):,}"
    return str(value)


def markdown_table(frame: pd.DataFrame, floatfmt: str = ".4f") -> str:
    """Render a DataFrame as a GitHub-flavoured markdown table.

    Avoids the optional ``tabulate`` dependency used by ``DataFrame.to_markdown``.
    """
    if frame.empty:
        return "_empty_"

    def _cell(column: str, value: Any) -> str:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return "n/a"
        if isinstance(value, (float, np.floating)):
            return f"{float(value):{floatfmt}}"
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return f"{int(value):,}"
        return str(value)

    columns = list(frame.columns)
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    sep = "| " + " | ".join("---" for _ in columns) + " |"
    rows = [
        "| " + " | ".join(_cell(c, row[c]) for c in columns) + " |" for _, row in frame.iterrows()
    ]
    return "\n".join([header, sep, *rows])


def write_experiment_report(
    results: dict[str, dict[str, Any]],
    stats: dict[str, Any] | None = None,
    out_dir: Path = REPORTS_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> Path:
    """Write a markdown experiment report with the measured numbers only.

    ``out_dir`` receives the markdown report, ``metrics_dir`` receives the
    machine-readable ``comparison.json``. Tests point both at a temp dir so
    they never touch the committed artefacts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    table = comparison_table(results)
    lines = [
        "# GraphGuard AI - Experiment Report",
        "",
        "All numbers below are produced by `make evaluate` on this machine.",
        "No metric in this file is hand-written.",
        "",
    ]
    if stats:
        lines += [
            "## Dataset (measured)",
            "",
            f"- Nodes: {_fmt_int(stats.get('n_nodes'))}",
            f"- Edges: {_fmt_int(stats.get('n_edges'))}",
            f"- Features: {_fmt_int(stats.get('n_features'))}",
            f"- Labelled: {_fmt_int(stats.get('n_labelled'))} "
            f"(illicit {_fmt_int(stats.get('n_illicit'))} / "
            f"licit {_fmt_int(stats.get('n_licit'))} / "
            f"unknown {_fmt_int(stats.get('n_unknown'))})",
            f"- Split: {json.dumps(stats.get('split_definition', {}))}",
            "",
        ]
    lines += ["## Model comparison (test period)", ""]
    if table.empty:
        lines.append("_No evaluation results found yet. Run `make evaluate`._")
    else:
        lines.append(markdown_table(table))
        lines += [
            "",
            "Primary metric: **PR-AUC** (imbalanced positive class).",
            "",
        ]
        best = table.iloc[0]
        lines += [
            "## Headline result",
            "",
            f"- Best model by PR-AUC: **{best['model']}** (PR-AUC = {best['pr_auc']:.4f})",
            f"- Test samples: {_fmt_int(best.get('n_samples'))}",
            "",
        ]
    lines += [
        "## Notes",
        "",
        "- Evaluation is time-aware: "
        f"train = t{1}..t{TRAIN_TIME_MAX}, "
        f"val = t{VAL_TIME_MIN}..t{VAL_TIME_MAX}, "
        f"test = t{TEST_TIME_MIN}..t{TEST_TIME_MAX} (most recent period).",
        "- GNNs are evaluated in a **transductive** setting (full graph visible "
        "during training; only labels are masked).",
        "- Training/inference times are wall-clock seconds on CPU.",
        "",
    ]
    path = out_dir / "experiment_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")

    # machine-readable comparison
    metrics_dir.mkdir(parents=True, exist_ok=True)
    table.to_json(metrics_dir / "comparison.json", orient="records", indent=2)
    return path


def main(argv: list[str] | None = None) -> int:
    """CLI: load metrics, render plots, write the experiment report."""
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate all trained models.")
    parser.add_argument("--metrics-dir", type=Path, default=METRICS_DIR)
    args = parser.parse_args(argv)

    results = load_all_metrics(args.metrics_dir)
    if not results:
        print("[evaluate] no metrics found - train models first (make train-*).")
        return 1

    stats_path = Path(PROCESSED_DIR) / "dataset_stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else None

    print(f"[evaluate] loaded metrics for: {', '.join(sorted(results))}")
    table = comparison_table(results)
    print(table.to_string(index=False))

    plots = [
        plot_roc_curves(results),
        plot_pr_curves(results),
        plot_confusion_matrices(results),
        plot_comparison(results),
    ]

    # training curves for GNNs
    curves: dict[str, dict[str, list]] = {}
    for history_path in sorted(METRICS_DIR.glob("history_*.json")):
        name = history_path.stem.replace("history_", "")
        curves[name] = json.loads(history_path.read_text(encoding="utf-8"))
    if curves:
        plots.append(plot_training_curves(curves))

    report = write_experiment_report(results, stats)
    for path in plots:
        if path:
            print(f"[evaluate] wrote {path}")
    print(f"[evaluate] wrote {report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
