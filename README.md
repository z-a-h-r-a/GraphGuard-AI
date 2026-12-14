# GraphGuard AI — Fraud Detection with Graph Neural Networks vs Traditional ML

**Day 03 · 30 Days – 30 Projects**

An intelligent fraud-detection system built on the **Elliptic Bitcoin Transaction
Dataset**, comparing Graph Neural Networks (GCN, GraphSAGE) against classical
tabular baselines (Logistic Regression, XGBoost) under a strict **time-aware**
evaluation protocol — with a professional Streamlit investigation platform on top.

Everything reported here is produced by the pipeline on this machine
(`make evaluate` → `outputs/reports/experiment_report.md`). No metric in this
README is hand-written.

---

## 1. Project Overview

| | |
|---|---|
| **Goal** | Answer one research question with reproducible evidence: *can GNNs detect suspicious transactions better than tabular ML by exploiting relationships between transactions?* |
| **Dataset** | Elliptic Bitcoin Transaction Dataset — 203,769 transactions, 234,355 directed edges, 166 features, 49 time steps |
| **Models** | Logistic Regression · XGBoost · GCN · GraphSAGE |
| **Primary metric** | **PR-AUC** (positive class ≈ 4.6 % in the test period) |
| **Runtime** | CPU-only — preprocessing ≈ 2 min, baselines ≈ 14 s, GNNs ≈ 2–3 min each |
| **Deliverables** | Tested library (`src/`), 5-page Streamlit app, experiment report, Docker image |

**Headline result (measured):** XGBoost wins on PR-AUC (**0.5525**), ahead of
GraphSAGE (0.4244), GCN (0.3504) and Logistic Regression (0.1968). Graph message
passing beats the linear baseline by a wide margin but does **not** beat a
well-tuned boosted tree on this dataset — the honest answer to the research
question, discussed in §7 and §8.

---

## 2. Problem Statement

Fraud detection in financial graphs is hard because:

1. **Labels are rare** — only 9.8 % of labelled transactions are illicit (4.6 %
   inside the test period), so accuracy is meaningless and precision/recall
   trade-offs dominate.
2. **Labels are partial** — 77 % of transactions are unlabelled, so the model
   must cope with partial supervision.
3. **Context matters** — a transaction looks different depending on *who* it
   interacts with; tabular models only see the row, not the neighbourhood.
4. **Time matters** — training on the future and testing on the past would be
   leakage; a random split would flatter every model.

**Research question**

> Can Graph Neural Networks detect suspicious financial transactions more
> effectively than traditional tabular machine learning by exploiting
> relationships between transactions?

This project answers it with a controlled experiment: same dataset, same
temporal split, same labelled test transactions, four models, one metric suite.

---

## 3. Dataset

Full details: [`docs/dataset.md`](docs/dataset.md).

| property | measured value |
|---|---|
| Source | [Kaggle — Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) (mirror: Hugging Face `yhoma/elliptic-bitcoin-dataset`) |
| Nodes (transactions) | **203,769** |
| Directed edges (`u → v` = value flow) | **234,355** |
| Features | **166** (94 local + 72 one-hop aggregated) |
| Time steps | **49** (≈ 2 weeks each) |
| Labelled | 46,564 — illicit **4,545** / licit 42,019 |
| Unlabelled (unknown) | 157,205 (77 %) |
| Illicit share of labelled | 9.76 % |
| Missing feature values | 0 (imputation implemented anyway, train-period medians) |

**Temporal split** (defined in `src/config.py`, enforced by tests):

```
t1 ─────────────── t34 │ t35 ────── t41 │ t42 ────── t49
       train           │      val        │      test
   29,894 labelled     │   7,829         │   8,841 (408 illicit)
```

**Data acquisition** — `make download-data` tries (1) the Kaggle API, (2) a
public Hugging Face mirror, (3) prints manual instructions. Raw files are
**never committed**; `data/raw/MANIFEST.txt` records sizes and SHA-256 hashes.

**Known leakage issue (documented, not hidden):** features f23–f94 (address
history computed in 2019) and f131–f166 (transactions spending this
transaction's outputs *later*) contain future information. The reported
benchmark uses the full feature set for comparability with published results;
a leakage-reduced 58-feature variant (`--feature-set past`) is implemented and
documented in [`docs/methodology.md`](docs/methodology.md).

---

## 4. Architecture

```mermaid
flowchart LR
    A[Kaggle / HF mirror] --> B["download.py<br/>make download-data"]
    B --> C["data/raw/*.csv"]
    C --> D["preprocessing.py<br/>make preprocess"]
    D --> E["data/processed/<br/>features · labels · masks · edge_index"]

    E --> F["graph_builder.py<br/>NetworkX DiGraph / PyG Data"]
    F --> G["analysis.py + visualization.py<br/>make explore → outputs/figures/"]

    E --> H["baseline.py<br/>LogisticRegression · XGBoost"]
    E --> I["gcn.py · graphsage.py"]
    H --> J["train_baseline.py<br/>make train-baseline"]
    I --> K["train_gnn.py<br/>make train-gnn"]

    J --> L["evaluation.py<br/>make evaluate"]
    K --> L
    L --> M["outputs/metrics · figures · report"]
    M --> N["explainability/explain.py<br/>SHAP · linear · grad×input"]

    E --> O["inference/predictor.py<br/>FraudPredictor"]
    M --> O
    N --> O
    O --> P["Streamlit app<br/>5 pages · Plotly · cached"]
```

![Architecture](images/architecture.png)

**Component roles** are documented in [`docs/architecture.md`](docs/architecture.md)
(mermaid diagram, artefact map, design decisions). In short:

- `src/data/` — acquisition, preprocessing, graph construction
- `src/graph/` — statistics and static visualisation
- `src/models/` — model definitions (tabular + GNN)
- `src/training/` — training loops, metrics, reports
- `src/explainability/`, `src/inference/` — attribution and serving layer
- `app/` — Streamlit UI split into pages, components and cached accessors
- `tests/` — 47 unit tests on synthetic fixtures (no dataset download needed)

---

## 5. Technologies

| layer | stack |
|---|---|
| Data | Python 3.11+, pandas, NumPy, pyarrow (parquet) |
| Graph | NetworkX (analysis / UI), PyTorch Geometric (GCNConv, SAGEConv) |
| ML | scikit-learn, XGBoost, joblib |
| Deep learning | PyTorch (CPU wheels) |
| Explainability | SHAP (TreeExplainer), gradient × input |
| Visualisation | matplotlib (static), Plotly (interactive) |
| Application | Streamlit, custom light theme |
| Quality | pytest, ruff, GitHub Actions CI |
| Packaging | Makefile + PowerShell script, Docker / Docker Compose |

---

## 6. Methodology

Full write-up: [`docs/methodology.md`](docs/methodology.md).

**Baselines (no graph).** `StandardScaler → LogisticRegression(class_weight="balanced")`
and XGBoost (`hist`, `scale_pos_weight = n_neg/n_pos`, optional 4-point grid
search on validation PR-AUC via `--tune`). Features only — no message passing.

**GNNs.** Two-layer GCN and GraphSAGE (`hidden=64`, `ReLU`, `dropout=0.5`,
linear head), full-batch **transductive** training:

- the whole graph is visible, but **only train-period labels** enter the loss;
  val/test labels are never optimised against;
- edges beyond the label horizon are dropped (`edge_index_horizon.npy`);
- features z-scored with **train-period** statistics (stored in the checkpoint
  and re-applied at inference);
- inverse-frequency class weights;
- early stopping on **validation PR-AUC** (patience 25), best checkpoint saved.

**Protocol.** One split (train ≤ t34 / val t35–41 / test t42–49), one test set
(8,841 labelled transactions), seed 42, metrics: accuracy, precision, recall,
F1, ROC-AUC, PR-AUC, confusion matrix, training time, inference time.

**Explainability.** SHAP for XGBoost, exact linear contributions for logistic
regression, gradient × input for GNNs, each wrapped with neighbourhood context
(label mix + mean neighbour risk). GNNExplainer is available offline for a few
nodes — too slow for interactive use on 204 k nodes. **No attribution is
presented as causal.**

**Risk bands** (policy, adjustable in the app sidebar): Low `< 0.30`,
Medium `0.30–0.60`, High `≥ 0.60` fraud probability.

---

## 7. Results & Benchmarks

All numbers below come from `outputs/metrics/*.json` on this machine
(CPU, seed 42) and are reproduced by `make evaluate`. Test period = **t42–t49**,
**8,841 labelled transactions (408 illicit)**.

![Model comparison](outputs/figures/model_comparison.png)

| model | accuracy | precision | recall | F1 | ROC-AUC | **PR-AUC** | train (s) | inference (ms / 1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | 0.9667 | 0.7007 | 0.4877 | 0.5751 | 0.8396 | **0.5525** | 11.0 | 2.70 |
| **GraphSAGE** | 0.9378 | 0.3650 | 0.4706 | 0.4111 | 0.8788 | **0.4244** | 152.3 | 1.25 |
| **GCN** | 0.9315 | 0.3167 | 0.4191 | 0.3608 | 0.8500 | **0.3504** | 181.5 | 1.17 |
| Logistic Regression | 0.7282 | 0.1237 | 0.8039 | 0.2144 | 0.8548 | **0.1968** | 2.5 | 2.30 |

Confusion matrices (test period):

| model | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| XGBoost | 8,348 | 85 | 209 | 199 |
| GraphSAGE | 8,099 | 334 | 216 | 192 |
| GCN | 8,064 | 369 | 237 | 171 |
| Logistic Regression | 6,110 | 2,323 | 80 | 328 |

![ROC curves](outputs/figures/roc_curves.png)
![Precision-recall curves](outputs/figures/pr_curves.png)
![Confusion matrices](outputs/figures/confusion_matrices.png)
![Training curves](outputs/figures/training_curves.png)

### Interpretation

- **Does the GNN improve performance?** Yes — *relative to the linear baseline*.
  GraphSAGE lifts PR-AUC from 0.1968 → 0.4244 (+116 %) and GCN to 0.3504, with
  far fewer false positives (334 vs 2,323). The graph clearly carries signal a
  row-wise linear model cannot use.
- **Does graph information beat strong tabular ML?** **No, not here.** XGBoost
  reaches 0.5525 PR-AUC with 14× less training time. The likely reasons are in
  §8: the 166 features already contain one-hop aggregates (the tabular model
  partially "sees" the graph), the graph is sparse/chain-like, and a 2-layer
  full-batch GNN has only 29,894 labelled nodes to learn from.
- **ROC-AUC vs PR-AUC:** GraphSAGE has the best ROC-AUC (0.8788) but a worse
  PR-AUC than XGBoost — exactly why PR-AUC is the primary metric: ROC-AUC is
  dominated by the abundant negatives.
- **False negatives matter most in fraud** (missed illicit tx): XGBoost misses
  209/408, GraphSAGE 216/408, GCN 237/408, LogReg 80/408 (but at the cost of
  2,323 false alarms).
- **Computational cost:** XGBoost trains in ~11 s and scores 1 k transactions in
  ~2.7 ms; GNNs need ~2.5–3 min of CPU training and ~1.2 ms per 1 k nodes for a
  full-graph pass. Wall-clock timings fluctuate with machine load; the
  PR-AUC/F1 numbers are deterministic run-to-run (seed 42).

The complete, machine-generated report is
[`outputs/reports/experiment_report.md`](outputs/reports/experiment_report.md).

---

## 8. Limitations & Trade-offs

1. **XGBoost wins on this dataset** — reported as measured, not hidden. A GNN
   advantage would require different data (e.g. raw graph structure without
   pre-aggregated features), deeper/different architectures, or inductive
   settings with true future graphs.
2. **Feature leakage in the full feature set** (f23–f94, f131–f166) inflates
   *every* model's score. The `--feature-set past` variant exists precisely to
   measure this; the main benchmark keeps the full set for comparability with
   the literature.
3. **Transductive GNN setting** — the graph structure of the test period is
   visible during training (labels are not). This is standard for
   node-classification benchmarks but is *not* the same as deploying on a
   graph that arrives later. Claims are limited accordingly.
4. **Partial labels** — 77 % of nodes are unlabelled; "unknown" is excluded
   from all metrics, so reported scores describe labelled nodes only.
5. **Single split, single seed** — one temporal split (no rolling-origin
   backtest) and seed 42. Confidence intervals are not estimated.
6. **Threshold-dependent metrics at 0.5** — precision/recall/F1 use the default
   threshold; the operating point would be tuned differently in production.
7. **Class imbalance** — 408 illicit test cases; small changes in recall move
   F1 noticeably.
8. **CPU-only, full-batch** — no neighbour sampling, no mini-batching; fine for
   204 k nodes, not for graphs an order of magnitude larger.
9. **Risk bands are policy, not statistics** — 0.30/0.60 are documented
   defaults, not calibrated probabilities.
10. **Attributions are not causal** — SHAP/gradient × input describe what the
    model used, never why a transaction is genuinely illicit.

---

## 9. Screenshots / Demo

> **Placeholders — to be captured from a live run.** No fabricated screenshots
> are shipped. After `make run`, capture the five pages and drop them here.

| page | file |
|---|---|
| Landing / pipeline status | `images/dashboard.png` *(todo)* |
| Executive Dashboard | `images/dashboard_page.png` *(todo)* |
| Graph Explorer | `images/graph_explorer.png` *(todo)* |
| Model Laboratory | `images/model_lab.png` *(todo)* |
| Fraud Detection | `images/fraud_detection.png` *(todo)* |
| Demo recording | `images/demo.gif` *(todo)* |

Real generated artefacts you can inspect right now:

| | |
|---|---|
| Sampled transaction network | `outputs/figures/graph_overview.png` |
| Degree distributions | `outputs/figures/degree_distribution.png` |
| Graph across time steps | `outputs/figures/graph_across_time.png` |
| Experiment report | `outputs/reports/experiment_report.md` |
| Architecture diagram | `images/architecture.png` |

---

## 10. How to Run

### Requirements

- Python **3.11+** (tested on 3.11–3.14), ~3 GB disk for dependencies and data
- No GPU required — everything runs on CPU
- Optional: Docker, Kaggle API credentials (a public mirror works without them)

### Quick start (Linux / macOS)

```bash
cd Day-03-Graph-ML-Fraud-Detection
make setup            # pip install -r requirements.txt (CPU torch)
make download-data    # ~700 MB into data/raw/ (Kaggle or HF mirror)
make preprocess       # processed arrays + measured dataset statistics
make explore          # EDA figures → outputs/figures/
make train-baseline   # Logistic Regression + XGBoost   (~14 s)
make train-gnn        # GCN + GraphSAGE                (~3 min each)
make evaluate         # metrics, curves, experiment report
make run              # Streamlit → http://localhost:8501
```

### Quick start (Windows PowerShell — no `make` required)

```powershell
cd Day-03-Graph-ML-Fraud-Detection
.\scripts\pipeline.ps1 setup
.\scripts\pipeline.ps1 download-data
.\scripts\pipeline.ps1 preprocess
.\scripts\pipeline.ps1 explore
.\scripts\pipeline.ps1 train-baseline
.\scripts\pipeline.ps1 train-gnn
.\scripts\pipeline.ps1 evaluate
.\scripts\pipeline.ps1 run        # → http://localhost:8501
```

Equivalent raw commands (any OS):

```bash
python -m src.data.download
python -m src.data.preprocessing
python -m src.graph.visualization
python -m src.training.train_baseline
python -m src.training.train_gnn
python -m src.training.evaluation
python -m streamlit run app/app.py
```

### Testing & linting

```bash
make test      # pytest — 47 tests on synthetic fixtures, no dataset needed
make lint      # ruff check src app tests
```

### Docker (reproducible CPU demo)

```bash
docker compose up -d --build    # → http://localhost:8501
docker compose down
```

The image contains code + precomputed metrics/figures only (≈ CPU torch, no
CUDA). `data/processed/` and `outputs/` are bind-mounted from the host, so run
`preprocess` on the host first for full inference. PyTorch Geometric installs
from PyPI against the CPU torch wheel (`--extra-index-url
https://download.pytorch.org/whl/cpu` in `requirements.txt`).

### Project layout

```
Day-03-Graph-ML-Fraud-Detection/
├── README.md · Makefile · Dockerfile · docker-compose.yml
├── requirements.txt · ruff.toml · .gitignore
├── docs/            architecture.md · methodology.md · dataset.md
├── data/            raw/ (gitignored) · processed/ (gitignored)
├── notebooks/       01_graph_exploration.ipynb
├── src/             data/ graph/ models/ training/ explainability/ inference/
├── app/             app.py · pages/1..5 · components/ · utils/
├── tests/           47 tests (fixtures, no download)
├── scripts/         pipeline.ps1 · make_architecture_diagram.py
├── images/          architecture.png (+ screenshot placeholders)
└── outputs/         metrics/ figures/ reports/ (committed) · models/ (gitignored)
```

CI runs `ruff check` + `pytest` on every push touching this folder
(`.github/workflows/ci-day03.yml`).

---

## 11. Future Improvements

1. **Leakage-free benchmark as the default** — run and publish the
   `--feature-set past` variant as the headline table, with the full set as an
   upper bound.
2. **Rolling-origin evaluation** — several train/test windows instead of one
   split, with mean ± std PR-AUC and significance tests.
3. **Inductive GNN evaluation** — train on the graph up to t_k, freeze, then
   score a genuinely future subgraph (no test-period structure visible).
4. **Richer architectures** — GAT (attention), HeteroGraph with transaction-type
   edges, temporal encoding of time steps, GraphSAINT/NeighborLoader sampling.
5. **Hyperparameter search** — Optuna over hidden size, layers, dropout, lr,
   plus class-weight and threshold tuning on validation PR-AUC.
6. **Calibration** — Platt/ isotonic calibration so risk bands mean something
   probabilistic; report Brier score and reliability diagrams.
7. **Cost-sensitive objective** — tune the operating point to a fixed review
   budget (e.g. top-500 alerts/day) and report precision@k.
8. **Full GNNExplainer in the app** — precompute explanations for a curated set
   of interesting transactions and ship them as artefacts.
9. **Model registry & monitoring** — MLflow, drift checks on feature
   distributions and PR-AUC over time.
10. **Screenshots & demo GIF** — capture the five pages after a live run (§9).

---

### Repository & author notes

- Part of the [30 Days – 30 Projects](../README.md) challenge (Day 03).
- Quick status and tested commands: [`PROJECT_STATUS.md`](PROJECT_STATUS.md).
- Dataset license and provenance: [`docs/dataset.md`](docs/dataset.md).
