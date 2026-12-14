"""GraphGuard AI - Intelligent Fraud Detection Platform (home / landing).

Run with:  streamlit run app/app.py      (or `make run`)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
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

from app.components.ui import error_box, info_box, kpi_row, section_title
from app.utils.cache import load_stats, model_inventory, pipeline_status
from app.utils.theme import GREEN, MUTED, PAGE_CONFIG, TEXT, inject_theme

st.set_page_config(**PAGE_CONFIG)
inject_theme()

st.markdown(
    """
    # 🛡️ GraphGuard AI
    ### Intelligent Fraud Detection Platform — Graph Neural Networks vs Traditional ML
    """,
    unsafe_allow_html=True,
)
st.caption("Day 03 · 30 Days – 30 Projects · Elliptic Bitcoin Transaction Dataset")

status = pipeline_status()
stats = load_stats()

if stats is None:
    error_box(
        "<b>Processed data not found.</b><br>"
        "Run <code>make download-data</code> then <code>make preprocess</code> "
        "(or <code>make setup</code> for the full pipeline) and reload this page."
    )
    st.stop()

models = model_inventory()
trained = [m for m in models if m["has_metrics"]]
best = None
if trained:
    best = max(
        trained,
        key=lambda m: m["payload"]["metrics"].get("pr_auc", -1),
    )

kpi_row(
    [
        ("Transactions", f"{stats['n_nodes']:,}", "graph nodes"),
        ("Graph edges", f"{stats['n_edges']:,}", "directed transaction flows"),
        ("Labelled", f"{stats['n_labelled']:,}", "supervised examples"),
        (
            "Illicit share",
            f"{stats['illicit_share_of_labelled']:.1%}",
            "of labelled transactions",
        ),
        (
            "Best model",
            best["model"].replace("_", " ").title() if best else "—",
            f"PR-AUC {best['payload']['metrics']['pr_auc']:.4f}" if best else "train models first",
        ),
        ("Models evaluated", f"{len(trained)} / 4", "logreg · xgboost · gcn · graphsage"),
    ],
    columns=3,
)

st.divider()
section_title("Pipeline status", "Every stage is reproducible with a single make target")

labels = {
    "raw_data": ("Raw dataset", "make download-data"),
    "processed": ("Preprocessing", "make preprocess"),
    "figures": ("EDA figures", "make explore"),
    "baseline_models": ("Tabular baselines", "make train-baseline"),
    "gnn_models": ("GNN models", "make train-gnn"),
    "metrics": ("Evaluation report", "make evaluate"),
    "report": ("Experiment report", "make evaluate"),
}
cols = st.columns(len(labels))
for i, (key, (label, cmd)) in enumerate(labels.items()):
    with cols[i]:
        ok = status.get(key, False)
        st.markdown(
            f"""
            <div class="gg-card" style="text-align:center;padding:12px 8px">
              <div style="color:{GREEN if ok else MUTED};font-size:1.3rem">
                {"✅" if ok else "⬜"}
              </div>
              <div style="font-size:0.82rem;color:{TEXT}">{label}</div>
              <div style="font-size:0.7rem;color:{MUTED}"><code>{cmd}</code></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
section_title("Navigate")

nav = st.columns(2)
with nav[0]:
    st.markdown(
        """
        - **📊 Executive Dashboard** — dataset KPIs, class & temporal structure, benchmark summary
        - **🕸️ Graph Explorer** — pick a transaction and inspect its neighbourhood
        - **🧪 Model Laboratory** — ROC / PR curves, confusion matrices, timings
        """
    )
with nav[1]:
    st.markdown(
        """
        - **🔍 Fraud Detection** — run any trained model on a transaction, with explanations
        - **📖 About & Methodology** — architecture, split design, limitations
        """
    )

info_box(
    "<b>Research question:</b> can Graph Neural Networks detect suspicious financial "
    "transactions more effectively than traditional tabular ML by exploiting relationships "
    "between transactions? All numbers shown in this app are measured from "
    "<code>outputs/metrics/</code> — nothing is hard-coded."
)
