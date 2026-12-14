"""Page 4 - interactive fraud investigation interface."""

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

import numpy as np
import streamlit as st

from app.components.charts import feature_contribution_chart, network_chart, probability_gauge
from app.components.ui import (
    error_box,
    info_box,
    kpi_row,
    risk_color,
    section_title,
    warn_box,
)
from app.utils.cache import (
    get_predictor,
    load_labels,
    load_stats,
    load_time_steps,
    load_tx_ids,
    model_inventory,
)
from app.utils.theme import inject_theme
from src.config import RISK_THRESHOLDS

st.set_page_config(page_title="Fraud Detection · GraphGuard AI", page_icon="🔍", layout="wide")
inject_theme()

st.markdown("## 🔍 Fraud Detection")
st.caption(
    "Investigate a single transaction with any trained model: risk score, "
    "neighbourhood and feature attribution."
)

stats = load_stats()
if stats is None:
    error_box("Processed data missing. Run <code>make preprocess</code> first.")
    st.stop()

inventory = model_inventory()
available = [m["model"] for m in inventory if m["has_metrics"]]
if not available:
    error_box(
        "No trained models available. Run <code>make train-baseline</code> and "
        "<code>make train-gnn</code>, then <code>make evaluate</code>."
    )
    st.stop()

labels = load_labels()
tx_ids = load_tx_ids()
time_steps = load_time_steps()
predictor = get_predictor()

# ------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Risk thresholds")
    st.caption(
        "Fraud probability bands. Documented in docs/methodology.md — "
        "these are *policy* thresholds, not model outputs."
    )
    medium_th = st.slider("Medium risk ≥", 0.05, 0.75, float(RISK_THRESHOLDS["medium"]), 0.05)
    high_th = st.slider("High risk ≥", 0.20, 0.95, float(RISK_THRESHOLDS["high"]), 0.05)
    if high_th <= medium_th:
        warn_box("High threshold must exceed the medium threshold — using defaults.")
        medium_th, high_th = RISK_THRESHOLDS["medium"], RISK_THRESHOLDS["high"]
    thresholds = {"medium": medium_th, "high": high_th}
    st.caption(f"Current bands: Low < {medium_th:.2f} ≤ Medium < {high_th:.2f} ≤ High")

# ------------------------------------------------------------ selectors
col_a, col_b, col_c = st.columns([2, 2, 1])
with col_a:
    default_nodes = np.where(labels != -1)[0]
    pick = st.selectbox(
        "Transaction",
        options=default_nodes.tolist(),
        key="fraud_node",
        format_func=lambda i: (
            f"node {i} · tx {tx_ids[i]} · t={time_steps[i]} · "
            f"{ {-1: 'unknown', 0: 'licit', 1: 'illicit'}[int(labels[i])] }"
        ),
    )
with col_b:
    model_name = st.selectbox(
        "Model",
        options=available,
        format_func=lambda n: n.replace("_", " ").title(),
    )
with col_c:

    def _random_node() -> None:
        st.session_state["fraud_node"] = int(np.random.default_rng().choice(default_nodes))

    st.button("🎲 Random", on_click=_random_node, width="stretch")

pick = int(pick)

# ------------------------------------------------------------- inference
with st.spinner(f"Running {model_name.replace('_', ' ')} ..."):
    try:
        record = predictor.predict_single(model_name, pick, thresholds)
    except Exception as exc:
        error_box(f"Inference failed: <code>{exc}</code>")
        st.stop()

band = record["risk_band"]
prob = record["fraud_probability"]

kpi_row(
    [
        ("Fraud risk score", f"{prob:.1%}", "P(illicit)"),
        ("Risk band", band, f"thresholds {thresholds['medium']:.2f} / {thresholds['high']:.2f}"),
        ("Model", model_name.replace("_", " ").title(), "single transaction inference"),
        ("Ground truth", record["ground_truth"], f"time step {record['time_step']}"),
    ],
    columns=4,
)

st.markdown(
    f"""
    <div class="gg-card" style="border-left:4px solid {risk_color(band)}">
      <div style="font-size:1.05rem">
        <b style="color:{risk_color(band)}">{band}</b> —
        model <b>{model_name}</b> estimates a
        <b>{prob:.1%}</b> probability that transaction
        <code>{record["tx_id"]}</code> (node {record["node_idx"]}, t={record["time_step"]})
        is illicit. Ground truth: <b>{record["ground_truth"]}</b>.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1, 2], gap="large")
with left:
    st.plotly_chart(probability_gauge(prob, band), width="stretch")
with right:
    section_title("Interpretation")
    st.markdown(
        f"""
        - **Low risk** (&lt; {thresholds["medium"]:.2f}): the model sees nothing unusual —
          *not* a guarantee of legitimacy.
        - **Medium risk** ({thresholds["medium"]:.2f}–{thresholds["high"]:.2f}):
          worth a human review.
        - **High risk** (≥ {thresholds["high"]:.2f}): strong model suspicion —
          still not proof of fraud.
        - Confidence is **not** certainty: this is a supervised score trained on
          historical labels, evaluated in a transductive setting.
        """
    )

st.divider()

# ---------------------------------------------------------- explanation
section_title("Explanation", "what the model relied on for this prediction")
try:
    explanation = predictor.explain(model_name, pick)
except Exception as exc:
    warn_box(f"Explanation unavailable for this model: <code>{exc}</code>")
    explanation = None

if explanation:
    attr = explanation["attribution"]
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        st.plotly_chart(
            feature_contribution_chart(
                attr["top_features"],
                f"Top feature contributions — {attr['method'].replace('_', ' ')}",
            ),
            width="stretch",
        )
        st.caption(f"Method: {attr['method_note']}")
    with c2:
        nb = explanation["neighborhood"]
        st.markdown(
            f"""
            | neighbourhood fact | value |
            |---|---|
            | direct neighbours | **{nb["n_neighbors"]}** |
            | illicit neighbours | **{nb["n_illicit_neighbors"]}** |
            | licit neighbours | **{nb["n_licit_neighbors"]}** |
            | unknown neighbours | **{nb["n_unknown_neighbors"]}** |
            | illicit neighbour share | **{nb["illicit_neighbor_share"]:.1%}** |
            | mean neighbour risk | **{f"{nb['neighbor_mean_fraud_prob']:.3f}" if nb["neighbor_mean_fraud_prob"] is not None else "n/a"}** |
            """
        )
        info_box(explanation["disclaimer"])

st.divider()
section_title("Local graph neighbourhood")
with st.spinner("Extracting neighbourhood ..."):
    graph_nb = predictor.neighborhood(pick, hops=2, max_nodes=80)
st.plotly_chart(network_chart(graph_nb), width="stretch")
st.caption(
    "Node colour = ground-truth class; hover shows txId, degree and (when a model "
    "is loaded) the fraud probability of each neighbour."
)
