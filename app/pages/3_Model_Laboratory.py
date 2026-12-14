"""Page 3 - Model Laboratory: compare every trained model."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# `streamlit run` prepends the script's directory to sys.path; inside app/
# that makes app/app.py shadow the `app` package ("'app' is not a package").
# Force the project root to the front and drop the shadowing entry.
_pkg_dir = str(ROOT / "app")
while _pkg_dir in sys.path:
    sys.path.remove(_pkg_dir)
if sys.path[:1] != [str(ROOT)]:
    if str(ROOT) in sys.path:
        sys.path.remove(str(ROOT))
    sys.path.insert(0, str(ROOT))
_stale = sys.modules.get("app")
if _stale is not None and not hasattr(_stale, "__path__"):
    del sys.modules["app"]

import streamlit as st

from app.components.charts import (
    confusion_heatmap,
    model_comparison_chart,
    pr_chart,
    roc_chart,
    timing_chart,
    training_curves_chart,
)
from app.components.ui import error_box, kpi_row, section_title, warn_box
from app.utils.cache import load_comparison, load_history, load_metrics_all, load_stats
from app.utils.theme import inject_theme

st.set_page_config(page_title="Model Laboratory · GraphGuard AI", page_icon="🧪", layout="wide")
inject_theme()

st.markdown("## 🧪 Model Laboratory")
st.caption(
    "Logistic Regression · XGBoost · GCN · GraphSAGE — same temporal test period, "
    "same labelled transactions."
)

results = load_metrics_all()
if not results:
    error_box(
        "No evaluation results found. Run "
        "<code>make train-baseline</code> → <code>make train-gnn</code> → "
        "<code>make evaluate</code> first."
    )
    st.stop()

stats = load_stats()
table = load_comparison()

# ------------------------------------------------------- availability grid
expected = ["logistic_regression", "xgboost", "gcn", "graphsage"]
missing = [m for m in expected if m not in results]
if missing:
    warn_box(
        "Unavailable results (not yet trained/evaluated): "
        + ", ".join(f"<code>{m}</code>" for m in missing)
        + ". Measured rows below are never mixed with placeholders."
    )

kpi_row(
    [
        (
            "Models evaluated",
            f"{len(results)}",
            ", ".join(sorted(results)),
        ),
        (
            "Best PR-AUC",
            f"{table.iloc[0]['pr_auc']:.4f}" if len(table) else "—",
            table.iloc[0]["model"] if len(table) else "",
        ),
        (
            "Test samples",
            f"{int(table.iloc[0]['n_samples']):,}" if len(table) else "—",
            "labelled nodes, t=42–49"
            if stats is None
            else f"illicit rate {stats['splits']['test']['illicit'] / max(stats['splits']['test']['nodes'], 1):.1%}",
        ),
        ("Primary metric", "PR-AUC", "imbalance-aware"),
    ],
    columns=4,
)

st.divider()
section_title("Comparison table", "sorted by PR-AUC — click a column header to re-sort")
if len(table):
    display = table.copy()
    display["model"] = display["model"].str.replace("_", " ", regex=False).str.title()
    # seconds per 1 000 predictions -> milliseconds (readable, matches README)
    display = display.rename(columns={"inference_time_s_per_1k": "inference_ms_per_1k"})
    display["inference_ms_per_1k"] = display["inference_ms_per_1k"].astype(float) * 1000
    st.dataframe(
        display.style.format(
            {
                "accuracy": "{:.4f}",
                "precision": "{:.4f}",
                "recall": "{:.4f}",
                "f1": "{:.4f}",
                "roc_auc": "{:.4f}",
                "pr_auc": "{:.4f}",
                "train_time_s": "{:.2f}",
                "inference_ms_per_1k": "{:.2f}",
                "n_samples": "{:,.0f}",
            }
        ),
        width="stretch",
        hide_index=True,
    )

tab_roc, tab_pr, tab_cm = st.tabs(["ROC curves", "Precision–Recall", "Confusion matrices"])
with tab_roc:
    st.plotly_chart(roc_chart(results), width="stretch")
with tab_pr:
    st.plotly_chart(pr_chart(results), width="stretch")
with tab_cm:
    cols = st.columns(min(len(results), 4))
    for i, (name, payload) in enumerate(sorted(results.items())):
        with cols[i % len(cols)]:
            st.plotly_chart(
                confusion_heatmap(payload, name.replace("_", " ")),
                width="stretch",
            )

st.divider()
left, right = st.columns(2, gap="large")
with left:
    section_title("Performance overview")
    st.plotly_chart(model_comparison_chart(table), width="stretch")
with right:
    section_title("Computational cost (CPU)")
    st.plotly_chart(timing_chart(table), width="stretch")

# ------------------------------------------------------------ GNN curves
gnn_histories = {
    name: hist
    for name in ("gcn", "graphsage", "gcn_past", "graphsage_past")
    if (hist := load_history(name)) is not None
}
if gnn_histories:
    st.divider()
    section_title("GNN training curves", "early stopping on validation PR-AUC")
    for name, hist in gnn_histories.items():
        st.plotly_chart(
            training_curves_chart(hist, f"{name.replace('_', ' ')} — loss & val PR-AUC"),
            width="stretch",
        )

# ------------------------------------------------------- per-model details
st.divider()
section_title("Per-model run details")
for name, payload in sorted(results.items()):
    m = payload.get("metrics", {})
    with st.expander(f"{name.replace('_', ' ').title()}  ·  PR-AUC {m.get('pr_auc', 0):.4f}"):
        c = st.columns(4)
        c[0].metric("Accuracy", f"{m.get('accuracy', 0):.4f}")
        c[1].metric("Precision", f"{m.get('precision', 0):.4f}")
        c[2].metric("Recall", f"{m.get('recall', 0):.4f}")
        c[3].metric("F1", f"{m.get('f1', 0):.4f}")
        c = st.columns(4)
        c[0].metric("ROC-AUC", f"{m.get('roc_auc', 0):.4f}")
        c[1].metric("PR-AUC", f"{m.get('pr_auc', 0):.4f}")
        c[2].metric("Training time", f"{payload.get('train_time_s', 0):.1f} s")
        c[3].metric(
            "Inference / 1k",
            f"{float(payload.get('inference_time_s_per_1k', 0)) * 1000:.2f} ms",
        )
        st.json(
            {
                k: payload.get(k)
                for k in (
                    "kind",
                    "feature_set",
                    "edge_set",
                    "setting",
                    "best_epoch",
                    "epochs_run",
                    "hyperparameters",
                    "split",
                )
                if payload.get(k) is not None
            }
        )
