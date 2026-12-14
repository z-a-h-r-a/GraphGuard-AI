"""Page 5 - About, methodology and limitations."""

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

from app.components.ui import kpi_row, section_title
from app.utils.cache import load_stats
from app.utils.theme import inject_theme

st.set_page_config(page_title="About · GraphGuard AI", page_icon="📖", layout="wide")
inject_theme()

st.markdown("## 📖 About & Methodology")

stats = load_stats()

# ------------------------------------------------------------------ hero
st.markdown(
    """
**GraphGuard AI** answers one research question:

> *Can Graph Neural Networks detect suspicious financial transactions more
> effectively than traditional tabular machine learning by exploiting
> relationships between transactions?*

It trains four models on the **Elliptic Bitcoin Transaction Dataset** under an
identical, time-aware evaluation protocol, then serves the results through an
interactive investigation platform.
"""
)

if stats:
    kpi_row(
        [
            ("Nodes", f"{stats['n_nodes']:,}", "transactions"),
            ("Edges", f"{stats['n_edges']:,}", "directed flows"),
            ("Features", f"{stats['n_features']}", "+ 58-feature past-only variant"),
            ("Time steps", f"{stats['n_time_steps']}", "≈2 weeks each"),
        ],
        columns=4,
    )

# ------------------------------------------------------------ architecture
section_title("System architecture")
architecture = ROOT / "images" / "architecture.png"
if architecture.exists():
    st.image(str(architecture), caption="GraphGuard AI — end-to-end pipeline")
st.markdown(
    """
```text
┌─────────────────────────┐
│  Elliptic Dataset       │  features (166) · classes · edgelist
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  Data Processing        │  label encoding · train-period median imputation
│  src/data/              │  temporal masks (t≤34 / 35–41 / 42–49)
└───────────┬─────────────┘
            ▼
┌─────────────────────────┐
│  Graph Construction     │  NetworkX DiGraph (analysis / explorer)
│  src/data/graph_builder │  PyG Data (edge_index, x, masks)
└───────┬─────────┬───────┘
        ▼         ▼
┌──────────────┐ ┌────────────────────┐
│ Tabular ML   │ │ Graph Neural Nets  │
│ LogisticReg  │ │ GCN                │
│ XGBoost      │ │ GraphSAGE (main)   │
│ src/models/  │ │ src/models/        │
└──────┬───────┘ └─────────┬──────────┘
       ▼                   ▼
┌─────────────────────────────────────┐
│  Evaluation  src/training/          │  same test period, PR-AUC primary
│  accuracy · precision · recall · F1 │  ROC/PR curves · confusion matrices
│  ROC-AUC · PR-AUC · timings         │  → outputs/metrics + reports
└──────────────────┬──────────────────┘
                   ▼
┌─────────────────────────────────────┐
│  Explainability  src/explainability │  SHAP · linear · gradient×input
└──────────────────┬──────────────────┘
                   ▼
┌─────────────────────────────────────┐
│  Streamlit app  app/                │  dashboard · explorer · laboratory
│  (loads artefacts, never trains)    │  detection · methodology
└─────────────────────────────────────┘
```
"""
)

# --------------------------------------------------------------- dataset
section_title("Dataset", "Elliptic Bitcoin Transaction Dataset (Kaggle)")
st.markdown(
    """
| property | value |
|---|---|
| source | <https://www.kaggle.com/datasets/ellipticco/elliptic-data-set> |
| nodes | 203,769 Bitcoin transactions |
| edges | 234,355 directed transaction flows |
| features | 166 per node (94 local incl. time step + 72 aggregated) |
| labels | `1` illicit · `2` licit · `unknown` |
| time | 49 steps ≈ 2 weeks each |
| license | see Kaggle dataset page (research use) |

**Known issues (Kaggle, Dec 2026):** features `f23–f94` summarise address
history computed at dataset-construction time, and `f131–f166` describe
transactions that spend this transaction's outputs *later*. Both leak future
information. GraphGuard therefore ships a **past-only feature variant**
(`f1–f22` + `f95–f130`) and reports it alongside the full-feature results —
full-feature numbers are an **upper bound**, not a real-time estimate.
"""
)

# ---------------------------------------------------------- methodology
section_title("Methodology")
st.markdown(
    """
**Temporal split (no random mixing of time):**

| period | time steps | role |
|---|---|---|
| train | 1 – 34 | fit model + imputation statistics |
| validation | 35 – 41 | early stopping / hyper-parameter selection |
| test | 42 – 49 | final reported metrics (most recent period) |

**GNN setting:** full-batch **transductive** training — the message-passing
graph includes all nodes (structure and features are visible during training),
but only training-period *labels* enter the loss. Validation/test labels are
never optimised on. We do **not** claim inductive generalisation to unseen
graphs.

**Edge direction** is preserved as in the raw edgelist (`u → v` = value flowed
from `u` to `v`); no symmetrisation is applied by default.

**Metrics:** PR-AUC is the primary metric (≈4.6% illicit in the test period);
accuracy is reported for completeness only. Class weights / `scale_pos_weight`
compensate the imbalance.

**Risk bands** are policy thresholds on the predicted probability (defaults:
medium ≥ 0.30, high ≥ 0.60) and are configurable in the Fraud Detection
sidebar. Model confidence is never presented as certainty of fraud.
"""
)

# ---------------------------------------------------------- limitations
section_title("Limitations")
st.markdown(
    """
1. **Feature-level leakage in the source dataset** (see above) — full-feature
   scores are optimistic; the past-only variant is the honest reference.
2. **Transductive evaluation** — test-node structure is visible during
   training; a production system would need inductive / streaming evaluation.
3. **Single dataset** — conclusions do not automatically transfer to other
   blockchains or payment networks.
4. **Anonymised features** — semantics are not published, which limits
   forensic interpretability of feature attributions.
5. **Attribution ≠ causation** — SHAP / gradient / linear contributions
   describe model behaviour, never money-flow causality.
6. **CPU-only training** — no neighbour sampling, no hyper-parameter search
   beyond a small XGBoost grid; a GPU budget would improve GNN tuning.
"""
)

# --------------------------------------------------------------- future
section_title("Future improvements")
st.markdown(
    """
- Inductive evaluation with `NeighborLoader` (train on past, score truly unseen nodes).
- Temporal GNNs (TGN / TGAT) that respect edge arrival order.
- Leakage-free feature re-computation from raw blockchain data.
- Calibrated probabilities (isotonic / Platt) and cost-sensitive thresholds.
- Model monitoring: drift dashboards on time-step aggregates.
- Explainability with GNNExplainer precomputed for a curated case library.
"""
)

with st.expander("Environment & artefacts"):
    from src.config import METRICS_DIR, MODELS_DIR, PROCESSED_DIR

    st.markdown(
        f"""
        - processed data: <code>{PROCESSED_DIR}</code>
        - models: <code>{MODELS_DIR}</code>
        - metrics: <code>{METRICS_DIR}</code>
        """
    )
    status_file = ROOT / "PROJECT_STATUS.md"
    if status_file.exists():
        st.markdown(status_file.read_text(encoding="utf-8")[:4000])
