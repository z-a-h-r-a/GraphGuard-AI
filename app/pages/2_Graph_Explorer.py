"""Page 2 - interactive transaction graph explorer."""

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

from app.components.charts import degree_histogram, network_chart
from app.components.ui import error_box, info_box, kpi_row, section_title
from app.utils.cache import load_labels, load_stats, load_tx_ids
from app.utils.theme import inject_theme

st.set_page_config(page_title="Graph Explorer · GraphGuard AI", page_icon="🕸️", layout="wide")
inject_theme()

st.markdown("## 🕸️ Graph Explorer")
st.caption(
    "Pick a transaction, extract its neighbourhood and inspect how licit / illicit "
    "activity is wired together."
)


@st.cache_resource(show_spinner=False)
def load_graph(edge_set: str = "horizon"):
    from src.data.graph_builder import build_networkx_graph, graph_statistics

    graph = build_networkx_graph(edge_set=edge_set)
    return graph, graph_statistics(graph)


stats = load_stats()
if stats is None:
    error_box("Processed data missing. Run <code>make preprocess</code> first.")
    st.stop()

labels = load_labels()
tx_ids = load_tx_ids()

with st.spinner("Loading transaction graph ..."):
    graph, gstats = load_graph()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Explorer settings")
    label_filter = st.selectbox(
        "Highlight / filter candidates",
        ["all", "illicit", "licit", "unknown"],
        index=0,
    )
    time_filter = st.slider(
        "Time step range",
        1,
        int(stats["n_time_steps"]),
        (1, int(stats["n_time_steps"])),
    )
    hops = st.slider("Neighbourhood hops", 1, 3, 2)
    max_nodes = st.slider(
        "Max nodes in view",
        20,
        250,
        120,
        step=10,
        help="Hard cap to keep the browser responsive.",
    )
    st.caption(f"Graph in use: {gstats['n_nodes']:,} nodes · {gstats['n_edges']:,} edges")

# ------------------------------------------------------------- node picker
from app.utils.cache import load_time_steps

time_steps = load_time_steps()
label_codes = {"illicit": 1, "licit": 0, "unknown": -1}
candidates = np.arange(len(tx_ids))
if label_filter != "all":
    candidates = candidates[labels == label_codes[label_filter]]
mask = (time_steps[candidates] >= time_filter[0]) & (time_steps[candidates] <= time_filter[1])
candidates = candidates[mask]

if len(candidates) == 0:
    error_box("No transactions match the current filters.")
    st.stop()


def _pick_random() -> None:
    if len(candidates):
        choice = int(np.random.default_rng().choice(candidates))
        st.session_state["node_pick"] = choice


col_a, col_b, col_c = st.columns([2, 2, 1])
with col_a:
    pick = st.selectbox(
        "Transaction node",
        options=candidates.tolist(),
        key="node_pick",
        format_func=lambda i: (
            f"node {i} · tx {tx_ids[i]} · t={time_steps[i]} · "
            f"{ {-1: 'unknown', 0: 'licit', 1: 'illicit'}[int(labels[i])] }"
        ),
    )
with col_b:
    tx_search = st.text_input("Or jump to txId", placeholder="e.g. 230425980")
    if tx_search.strip():
        matches = np.where(tx_ids.astype(str) == tx_search.strip())[0]
        if len(matches):
            st.session_state["node_pick"] = int(matches[0])
            st.rerun()
        else:
            st.warning("txId not found in the dataset.")
with col_c:
    st.button("🎲 Random", on_click=_pick_random, width="stretch")

pick = int(pick)

# --------------------------------------------------------------- extract
from src.data.graph_builder import neighborhood

with st.spinner("Extracting neighbourhood ..."):
    nodes = neighborhood(graph, pick, hops=hops, max_nodes=max_nodes)
    sub = graph.subgraph(nodes)

payload = {
    "center": int(pick),
    "nodes": [
        {
            "id": int(n),
            "tx_id": int(tx_ids[n]),
            "label": int(labels[n]),
            "label_name": {-1: "unknown", 0: "licit", 1: "illicit"}[int(labels[n])],
            "time_step": int(time_steps[n]),
            "degree": int(sub.degree(n)),
            "is_center": n == pick,
            "fraud_probability": None,
        }
        for n in sub.nodes()
    ],
    "edges": [{"source": int(u), "target": int(v)} for u, v in sub.edges()],
    "hops": hops,
    "truncated": len(nodes) >= max_nodes,
}

center_attrs = graph.nodes[pick]
kpi_row(
    [
        ("Selected tx", f"{tx_ids[pick]:,}", f"node index {pick}"),
        (
            "Ground truth",
            {-1: "unknown", 0: "licit", 1: "illicit"}[int(labels[pick])],
            f"time step {center_attrs['time_step']}",
        ),
        ("In-degree", f"{graph.in_degree(pick):,}", "incoming transactions"),
        ("Out-degree", f"{graph.out_degree(pick):,}", "outgoing transactions"),
        ("Neighbourhood size", f"{len(sub.nodes()):,}", f"{hops} hop(s)"),
        ("Edges in view", f"{sub.number_of_edges():,}", "directed"),
    ],
    columns=3,
)

if payload["truncated"]:
    info_box(
        f"Neighbourhood truncated to **{max_nodes} nodes** (largest view allowed). "
        "Increase the cap in the sidebar if you need more."
    )

left, right = st.columns([3, 2], gap="large")
with left:
    section_title("Local subgraph", "red = illicit · cyan = licit · grey = unknown")
    st.plotly_chart(network_chart(payload), width="stretch")

with right:
    section_title("Transaction details")
    st.markdown(
        f"""
        | field | value |
        |---|---|
        | txId | `{tx_ids[pick]}` |
        | node index | `{pick}` |
        | time step | `{center_attrs["time_step"]}` |
        | label | `{ {-1: "unknown", 0: "licit", 1: "illicit"}[int(labels[pick])] }` |
        | in / out degree | `{graph.in_degree(pick)}` / `{graph.out_degree(pick)}` |
        """
    )
    section_title("Neighbourhood labels")
    nb_labels = [labels[n] for n in sub.nodes() if n != pick]
    if nb_labels:
        nb_arr = np.asarray(nb_labels)
        st.markdown(
            f"""
            - illicit neighbours: **{int((nb_arr == 1).sum())}**
            - licit neighbours: **{int((nb_arr == 0).sum())}**
            - unknown neighbours: **{int((nb_arr == -1).sum())}**
            """
        )

st.divider()
section_title("Graph structure (measured on the full horizon graph)")
cols = st.columns(4)
cols[0].metric("Nodes", f"{gstats['n_nodes']:,}")
cols[1].metric("Edges", f"{gstats['n_edges']:,}")
cols[2].metric("Density", f"{gstats['density']:.6f}")
cols[3].metric("Weakly connected components", f"{gstats['n_weakly_connected_components']:,}")
cols = st.columns(4)
cols[0].metric("Avg in-degree", f"{gstats['avg_in_degree']:.2f}")
cols[1].metric("Max in-degree", f"{gstats['max_in_degree']:,}")
cols[2].metric("Avg out-degree", f"{gstats['avg_out_degree']:.2f}")
cols[3].metric("Max out-degree", f"{gstats['max_out_degree']:,}")

from src.data.graph_builder import degree_distribution

deg = degree_distribution(graph)
tab1, tab2 = st.tabs(["In-degree distribution", "Out-degree distribution"])
with tab1:
    st.plotly_chart(degree_histogram(deg["in"], "In-degree (log-log)"), width="stretch")
with tab2:
    st.plotly_chart(degree_histogram(deg["out"], "Out-degree (log-log)"), width="stretch")

# ------------------------------------------------- static EDA figures
from pathlib import Path as _Path

from src.config import FIGURES_DIR

figures = sorted(_Path(FIGURES_DIR).glob("*.png"))
if figures:
    with st.expander("Pre-rendered EDA figures (make explore)"):
        for fig_path in figures:
            st.image(str(fig_path), caption=fig_path.stem.replace("_", " "))
