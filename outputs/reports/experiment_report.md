# GraphGuard AI - Experiment Report

All numbers below are produced by `make evaluate` on this machine.
No metric in this file is hand-written.

## Dataset (measured)

- Nodes: 203,769
- Edges: 234,355
- Features: 166
- Labelled: 46,564 (illicit 4,545 / licit 42,019 / unknown 157,205)
- Split: {"train": "time_step <= 34", "val": "35 <= time_step <= 41", "test": "42 <= time_step <= 49"}

## Model comparison (test period)

| model | accuracy | precision | recall | f1 | roc_auc | pr_auc | train_time_s | inference_time_s | inference_time_s_per_1k | n_samples |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost | 0.9667 | 0.7007 | 0.4877 | 0.5751 | 0.8396 | 0.5525 | 11.0110 | 0.0442 | 0.0027 | 8,841 |
| graphsage | 0.9378 | 0.3650 | 0.4706 | 0.4111 | 0.8788 | 0.4244 | 152.2520 | 0.2539 | 0.0012 | 8,841 |
| gcn | 0.9315 | 0.3167 | 0.4191 | 0.3608 | 0.8500 | 0.3504 | 181.5110 | 0.2384 | 0.0012 | 8,841 |
| logistic_regression | 0.7282 | 0.1237 | 0.8039 | 0.2144 | 0.8548 | 0.1968 | 2.5410 | 0.0377 | 0.0023 | 8,841 |

Primary metric: **PR-AUC** (imbalanced positive class).

## Headline result

- Best model by PR-AUC: **xgboost** (PR-AUC = 0.5525)
- Test samples: 8,841

## Notes

- Evaluation is time-aware: train = t1..t34, val = t35..t41, test = t42..t49 (most recent period).
- GNNs are evaluated in a **transductive** setting (full graph visible during training; only labels are masked).
- Training/inference times are wall-clock seconds on CPU.
