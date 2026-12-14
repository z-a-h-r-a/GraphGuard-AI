# Architecture

## System diagram

```mermaid
flowchart LR
    subgraph Data
        A1[Kaggle / HF mirror] --> A2["src/data/download.py<br/>(make download-data)"]
        A2 --> A3["data/raw/*.csv<br/>+ MANIFEST.txt"]
        A3 --> A4["src/data/preprocessing.py<br/>(make preprocess)"]
        A4 --> A5["data/processed/<br/>features · labels · masks · edge_index"]
    end

    subgraph Graph["Graph layer"]
        A5 --> B1["src/data/graph_builder.py<br/>NetworkX DiGraph / PyG Data"]
        B1 --> B2["src/graph/analysis.py<br/>degree, components, class & time stats"]
        B2 --> B3["src/graph/visualization.py<br/>(make explore) → outputs/figures/"]
    end

    subgraph Models["Models"]
        A5 --> C1["src/models/baseline.py<br/>LogisticRegression · XGBoost"]
        A5 --> C2["src/models/gcn.py<br/>GCNConv ×2"]
        A5 --> C3["src/models/graphsage.py<br/>SAGEConv ×2"]
        C1 --> D1["src/training/train_baseline.py<br/>(make train-baseline)"]
        C2 --> D2["src/training/train_gnn.py<br/>(make train-gnn)"]
        C3 --> D2
    end

    subgraph Eval["Evaluation & explanation"]
        D1 --> E1["src/training/evaluation.py<br/>(make evaluate)"]
        D2 --> E1
        E1 --> E2["outputs/metrics/*.json"]
        E1 --> E3["outputs/figures/*.png"]
        E1 --> E4["outputs/reports/experiment_report.md"]
        E2 --> F1["src/explainability/explain.py<br/>SHAP · linear · grad×input"]
    end

    subgraph App["Streamlit application"]
        E2 --> G0["app/utils/cache.py<br/>cached read-only accessors"]
        A5 --> G0
        G0 --> G1["app/app.py<br/>landing + pipeline status"]
        G0 --> G2["1_Executive Dashboard"]
        G0 --> G3["2_Graph Explorer"]
        G0 --> G4["3_Model Laboratory"]
        G0 --> G5["4_Fraud Detection"]
        G0 --> G6["5_About & Methodology"]
        G2 & G3 & G4 & G5 & G6 --> G7["app/components/<br/>charts.py · ui.py · theme.py"]
        G5 --> H1["src/inference/predictor.py<br/>FraudPredictor (singleton)"]
        H1 --> F1
        H1 --> B1
    end

    style Data fill:#0f172a,stroke:#22d3ee,color:#e2e8f0
    style Graph fill:#0f172a,stroke:#818cf8,color:#e2e8f0
    style Models fill:#0f172a,stroke:#f59e0b,color:#e2e8f0
    style Eval fill:#0f172a,stroke:#a78bfa,color:#e2e8f0
    style App fill:#0f172a,stroke:#34d399,color:#e2e8f0
```

## Component roles

| component | role |
|---|---|
| `src/data/download.py` | Reproducible acquisition (Kaggle API → Hugging Face mirror → printed manual instructions). Writes `MANIFEST.txt` with SHA-256 checksums; never commits data. |
| `src/data/preprocessing.py` | Alignment, label encoding, train-period median imputation, temporal masks, PyG `edge_index`, measured `dataset_stats.json`. |
| `src/data/graph_builder.py` | `networkx.DiGraph` for exploration (attributes: txId, label, time step) and `torch_geometric.data.Data` for training. Direction preserved; optional symmetrisation. |
| `src/graph/analysis.py` | Degree distributions, class/temporal distributions, labelled ratio, connected components, density. |
| `src/graph/visualization.py` | Static matplotlib figures (class, temporal, degree, sampled network, graph across time) → `outputs/figures/`. |
| `src/models/baseline.py` | Logistic Regression pipeline and XGBoost factory (no graph input). |
| `src/models/gcn.py`, `src/models/graphsage.py` | Two-layer GNNs with ReLU, dropout and a linear head. |
| `src/training/train_baseline.py` | Time-aware fit + evaluation of the tabular models, optional small grid search. |
| `src/training/train_gnn.py` | Full-batch transductive training, class weights, early stopping on val PR-AUC, checkpoint with normalisation stats. |
| `src/training/evaluation.py` | Metric suite, comparison table, ROC/PR/confusion/training curves, markdown report. |
| `src/explainability/explain.py` | SHAP (XGBoost), exact linear attribution (LR), gradient × input (GNNs) + neighbourhood context. |
| `src/inference/predictor.py` | `FraudPredictor`: lazy data loading, model registry, batch/single prediction, risk bands, neighbourhood extraction, caching. |
| `app/` | Streamlit UI: `app.py` landing page + `pages/1..5`, `components/` charts & UI atoms, `utils/` cached accessors and theme. |
| `tests/` | Synthetic-fixture unit tests — no dataset download required. |

## Data flow artefacts

```
data/raw/            raw CSVs (gitignored) + MANIFEST.txt (committed)
data/processed/      node_features*.npy, node_labels.npy, time_steps.npy,
                     tx_ids.npy, edge_index*.npy, masks.npz, features.parquet,
                     feature_names*.json, dataset_stats.json      (gitignored)
outputs/models/      logistic_regression.joblib, xgboost.joblib,
                     gcn.pt, graphsage.pt                         (gitignored)
outputs/metrics/     <model>.json (metrics + y_true/y_prob), history_*.json,
                     comparison.json                              (committed)
outputs/figures/     EDA + evaluation PNGs                        (committed)
outputs/reports/     experiment_report.md                         (committed)
```

Committed artefacts mean the dashboard and the benchmark table work **immediately
after cloning**, without retraining. Model binaries and raw data stay out of
git.

## Key design decisions & trade-offs

1. **Single source of truth for configuration** — `src/config.py` holds paths,
   seeds, split boundaries, thresholds and defaults. The app, the training
   scripts and the tests import the same constants, so a split can never
   disagree between the report and the UI.
2. **Transductive GNN evaluation, stated explicitly** — full graph visible,
   labels masked by period. Honest about what the model sees at prediction
   time; no claim of inductive generalisation.
3. **Horizon edge set** — edges beyond the label horizon are dropped so that
   future transaction structure cannot leak into message passing.
4. **Full-batch training instead of mini-batching** — 204 k nodes / 234 k
   edges fit in CPU RAM; `NeighborLoader` remains an option for larger graphs.
   Simpler code, deterministic runs, no sampling noise.
5. **Metrics JSON keeps `y_true` / `y_prob`** (~190 kB per model) so ROC/PR
   curves can be redrawn without re-running inference.
6. **Graceful degradation** — the app never trains; missing models or data
   become status flags and typed errors (`ModelNotFoundError`) with the exact
   `make` command to fix them.
7. **No notebook-only logic** — the notebook is exploratory; every step that
   matters lives in `src/` so it can be tested and reused.
8. **CPU-first** — every default (torch CPU wheels, `tree_method=hist`,
   full-batch GNN) runs on a normal laptop; a GPU is never required.

## Application structure

```
app/
├── app.py                  # landing: KPIs, pipeline status, navigation
├── pages/
│   ├── 1_Dashboard.py      # executive dashboard
│   ├── 2_Graph_Explorer.py # interactive neighbourhood explorer
│   ├── 3_Model_Laboratory.py # benchmark curves & tables
│   ├── 4_Fraud_Detection.py  # single-transaction investigation
│   └── 5_About.py          # methodology & limitations
├── components/
│   ├── charts.py           # Plotly figure builders (pure functions)
│   └── ui.py               # KPI cards, boxes, section titles
└── utils/
    ├── cache.py            # st.cache_data / st.cache_resource accessors
    └── theme.py            # light fintech theme + CSS
```
