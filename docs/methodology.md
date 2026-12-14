# Methodology

## Research question

> Can Graph Neural Networks detect suspicious financial transactions more
> effectively than traditional tabular machine learning by exploiting
> relationships between transactions?

Everything below is designed to answer that question with **comparable,
time-aware, reproducible** numbers.

## 1. Evaluation protocol

### Temporal split (no random splits)

Random splits would leak future transactions into training. The Elliptic
dataset provides 49 time steps, so the split follows time:

```
t1 ──────────────── t34 │ t35 ─────── t41 │ t42 ─────── t49
        train            │      val        │      test
   29,894 labelled       │   7,829         │   8,841 (408 illicit)
```

Defined in `src/config.py` (`TRAIN_TIME_MAX`, `VAL_TIME_MIN/MAX`,
`TEST_TIME_MIN/MAX`) and asserted by `tests/test_data.py`:

- the three masks are **disjoint**,
- no unknown label ever enters a split,
- no node from a later period appears in an earlier split.

The test period is the most recent chunk of time → it mimics deploying the
model on future transactions.

### Metrics

Because the positive class is rare, the primary metric is **PR-AUC**
(average precision). Reported for every model on the same test nodes:

accuracy · precision · recall · F1 · ROC-AUC · PR-AUC · confusion matrix ·
training time · inference time.

Threshold-dependent metrics use 0.5 unless stated otherwise; the confusion
matrix therefore reflects that single operating point, while PR/ROC curves are
threshold-free.

### Reproducibility

- `SEED = 42` for numpy / torch / scikit-learn / XGBoost.
- Metrics, histories and curves are written to `outputs/metrics/`.
- Nothing in `outputs/metrics/` or `outputs/reports/` is hand-edited: it is
  all produced by `make evaluate`.

## 2. Classical baselines (no graph information)

| model | details |
|---|---|
| Logistic Regression | `StandardScaler` → `LogisticRegression(class_weight="balanced", max_iter=2000)` |
| XGBoost | `n_estimators=300, max_depth=6, lr=0.1, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=neg/pos, tree_method=hist` |

Both consume only the 164 transaction features (no message passing), are fit
on the train period, and are evaluated on validation (early model selection,
optional `--tune` grid) and test.

Entry point: `python -m src.training.train_baseline`.

## 3. Graph Neural Networks

Both models are implemented with PyTorch Geometric on a single `Data` object
(full-batch, CPU-friendly):

| model | layers | aggregation |
|---|---|---|
| GCN | `GCNConv(166→64) → ReLU → Dropout → GCNConv(64→64) → ReLU → Dropout → Linear(64→2)` | normalised symmetric degree weighting |
| **GraphSAGE** (primary) | `SAGEConv(166→64) → ReLU → Dropout → SAGEConv(64→64) → ReLU → Dropout → Linear(64→2)` | mean over the sampled neighbourhood |

Training details:

- **Full-batch transductive training.** The whole transaction graph (nodes and
  edges) is visible during training — this is the standard transductive
  node-classification setting. What is *masked* is the labels: only
  train-period labels contribute to the loss. Validation/test labels are never
  used for optimisation, and the reported test metrics are computed once with
  the best checkpoint.
  → The model therefore uses *graph structure and features* of future
  transactions but never their labels. This is stated explicitly wherever
  results appear, and it is why the setting is called transductive, not
  inductive.
- **Edge set = "horizon"**: edges whose endpoints exceed the label horizon are
  removed (`edge_index_horizon.npy`), so no post-horizon structure leaks into
  message passing.
- **Standardisation**: features are z-scored with mean/std computed on the
  training period only; the transform is stored in the checkpoint and re-applied
  identically at inference.
- **Class weights**: inverse-frequency weights on the two classes
  (`CrossEntropyLoss(weight=…)`), compensating the ≈ 11 % illicit rate in the
  training period.
- **Early stopping**: monitors validation **PR-AUC**, patience 25 epochs,
  best checkpoint written to `outputs/models/<model>.pt`.
- Training/validation loss and val PR-AUC are tracked per epoch in
  `outputs/metrics/history_<model>.json` and plotted by `make evaluate`.

Entry point: `python -m src.training.train_gnn --model graphsage|gcn|both`.

Reduced configuration (documented, not a full-dataset result):

```bash
python -m src.training.train_gnn --model graphsage --epochs 60 --patience 10
```

## 4. Explainability

| model family | method | caveat |
|---|---|---|
| XGBoost | SHAP `TreeExplainer` | exact for trees; correlated features share credit |
| Logistic Regression | exact linear contribution (coef × standardised value) | additive on the log-odds scale |
| GCN / GraphSAGE | gradient × input attribution | local sensitivity, **not** a Shapley value |
| any | neighbourhood context (label mix + mean neighbour risk) | descriptive, not causal |

`GNNExplainer` (mask optimisation) is available offline for a handful of
nodes via `python -m src.explainability.explain`; it is too slow for
interactive use on 204 k nodes, which is why the app uses gradient × input
plus graph context.

**No attribution produced by this project is a causal statement about money
laundering.** The UI repeats this disclaimer.

## 5. Risk bands (policy, not model output)

Configured in `src/config.py` (`RISK_THRESHOLDS`) and adjustable in the app
sidebar:

| band | fraud probability |
|---|---|
| Low risk | `p < 0.30` |
| Medium risk | `0.30 ≤ p < 0.60` |
| High risk | `p ≥ 0.60` |

These thresholds are an operational choice for triage. A model score is a
supervised estimate, not proof of fraud, and model confidence is never
presented as certainty.

## 6. Interpretation of the measured result

Run `make evaluate` and read `outputs/reports/experiment_report.md`. On this
machine the ranking by PR-AUC is:

1. **XGBoost** — best PR-AUC (see the report for the exact number),
2. GraphSAGE,
3. GCN,
4. Logistic Regression.

So the honest answer to the research question, *for this dataset, feature set
and split*, is: **graph message passing clearly beats a linear model but does
not beat a well-tuned gradient-boosted baseline on the full feature set.**

Likely reasons (discussed in the README):

- 166 features already contain one-hop aggregated neighbourhood information
  (f95…f166), so the tabular model partially "sees" the graph;
- the graph is sparse and mostly chain-like; informative neighbours are few;
- XGBoost handles the heterogeneous, non-linear feature scales better than a
  2-layer GNN trained full-batch with a small labelled set;
- GNNs are more expensive: ≈ 150–180 s training vs ≈ 2 s for XGBoost on CPU,
  and ≈ 0.25 s for a full-graph forward pass vs sub-millisecond tabular
  inference.

The `--feature-set past` variant exists to test whether the gap changes once
future-derived features are removed; any such run is labelled `*_past` in
`outputs/metrics/` so it is never confused with the main benchmark.
