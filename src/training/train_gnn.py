"""Train the Graph Neural Networks (GCN and GraphSAGE).

Usage:
    python -m src.training.train_gnn --model graphsage
    python -m src.training.train_gnn --model gcn --epochs 200

Design decisions
----------------
* Full-batch transductive training: the whole transaction graph is visible
  during training, but **only training-period labels** contribute to the loss.
  Validation/test labels are never used for optimisation.
* Class weights compensate the ~2% illicit base rate.
* Early stopping monitors validation PR-AUC (the imbalance-aware metric) and
  the best checkpoint is written to ``outputs/models/<model>.pt``.
* Edge set defaults to "horizon": edges touching time steps beyond the label
  horizon are dropped so that future transaction structure cannot leak into
  message passing (configurable with --edge-set full).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from src.config import (
    MODELS_DIR,
    PROCESSED_DIR,
    SEED,
    TRAINING_DEFAULTS,
)
from src.data.preprocessing import load_processed
from src.models.gcn import GCN
from src.models.graphsage import GraphSAGE
from src.training.evaluation import compute_metrics, save_metrics

MODEL_REGISTRY = {"gcn": GCN, "graphsage": GraphSAGE}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def build_data(
    processed_dir: Path,
    edge_set: str,
    feature_set: str = "full",
    standardize: bool = True,
) -> tuple[Data, dict, dict]:
    """Assemble the PyG ``Data`` object from processed artefacts.

    When ``standardize`` is True the node features are z-scored with mean/std
    computed **on the training period only** (no leakage). The returned norm
    dict must be stored in the checkpoint so inference applies the identical
    transform. Standardisation matters here: the raw ``time_step`` feature
    ranges 1-49 while most other Elliptic features are already z-scored, which
    otherwise drowns the neural model's input.
    """
    data = load_processed(processed_dir, feature_set=feature_set)
    edge_index = data["edge_index_horizon"] if edge_set == "horizon" else data["edge_index"]
    features = np.array(data["features"], dtype=np.float32, copy=True)
    labels = data["labels"].astype(np.int64)

    y = np.full(len(labels), -1, dtype=np.int64)
    masks = data["masks"]
    y[masks["train"]] = labels[masks["train"]]
    y[masks["val"]] = labels[masks["val"]]
    y[masks["test"]] = labels[masks["test"]]

    norm: dict = {"mean": None, "std": None}
    if standardize:
        train_x = features[masks["train"]]
        mean = train_x.mean(axis=0)
        std = train_x.std(axis=0) + 1e-6
        features = (features - mean) / std
        norm = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}

    graph = Data(
        x=torch.from_numpy(np.ascontiguousarray(features)),
        edge_index=torch.from_numpy(np.ascontiguousarray(edge_index.astype(np.int64))),
        y=torch.from_numpy(y),
    )
    graph.train_mask = torch.from_numpy(masks["train"])
    graph.val_mask = torch.from_numpy(masks["val"])
    graph.test_mask = torch.from_numpy(masks["test"])
    return graph, data, norm


def class_weights(labels: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights for the two classes on the training mask."""
    train_labels = labels[mask]
    n_pos = max(int((train_labels == 1).sum()), 1)
    n_neg = max(int((train_labels == 0).sum()), 1)
    total = n_pos + n_neg
    w_neg = total / (2 * n_neg)
    w_pos = total / (2 * n_pos)
    return torch.tensor([w_neg, w_pos], dtype=torch.float32)


@torch.no_grad()
def evaluate_split(model, graph: Data, mask: torch.Tensor) -> tuple[dict, np.ndarray]:
    """Return (metrics dict, positive-class probabilities) for a mask."""
    model.eval()
    logits = model(graph.x, graph.edge_index)
    prob = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    y_true = graph.y[mask].cpu().numpy()
    y_prob = prob[mask.cpu().numpy()]
    return compute_metrics(y_true, y_prob), y_prob


def train_gnn(
    model_name: str,
    processed_dir: Path = PROCESSED_DIR,
    edge_set: str = "horizon",
    feature_set: str = "full",
    epochs: int = TRAINING_DEFAULTS["epochs"],
    patience: int = TRAINING_DEFAULTS["patience"],
    lr: float = TRAINING_DEFAULTS["lr"],
    weight_decay: float = TRAINING_DEFAULTS["weight_decay"],
    hidden_channels: int = TRAINING_DEFAULTS["hidden_channels"],
    num_layers: int = TRAINING_DEFAULTS["num_layers"],
    dropout: float = TRAINING_DEFAULTS["dropout"],
    seed: int = SEED,
) -> dict:
    """Train one GNN end-to-end and persist checkpoint + metrics."""
    set_seed(seed)
    graph, raw, norm = build_data(processed_dir, edge_set, feature_set)
    suffix = "" if feature_set == "full" else "_past"
    run_name = f"{model_name}{suffix}"
    labels = raw["labels"].astype(np.int64)
    weights = class_weights(labels, raw["masks"]["train"])
    criterion = torch.nn.CrossEntropyLoss(weight=weights)

    model_cls = MODEL_REGISTRY[model_name]
    model = model_cls(
        in_channels=graph.x.size(1),
        hidden_channels=hidden_channels,
        num_classes=2,
        num_layers=num_layers,
        dropout=dropout,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_pr_auc = -1.0
    best_state = None
    best_epoch = -1
    history: dict[str, list] = {
        "train_loss": [],
        "val_loss": [],
        "val_pr_auc": [],
        "val_f1": [],
    }
    wait = 0

    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(graph.x, graph.edge_index)
        train_logits = logits[graph.train_mask]
        train_targets = graph.y[graph.train_mask]
        loss = criterion(train_logits, train_targets)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = logits[graph.val_mask]
            val_loss = F.cross_entropy(val_logits, graph.y[graph.val_mask], weight=weights).item()
            val_prob = torch.softmax(val_logits, dim=-1)[:, 1].cpu().numpy()
        val_true = graph.y[graph.val_mask].cpu().numpy()
        val_metrics = compute_metrics(val_true, val_prob)

        history["train_loss"].append(round(float(loss.item()), 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_pr_auc"].append(round(val_metrics["pr_auc"], 5))
        history["val_f1"].append(round(val_metrics["f1"], 5))

        if val_metrics["pr_auc"] > best_val_pr_auc:
            best_val_pr_auc = val_metrics["pr_auc"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            wait = 0
        else:
            wait += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  [{model_name}] epoch {epoch:3d} "
                f"train_loss={loss.item():.4f} val_loss={val_loss:.4f} "
                f"val_pr_auc={val_metrics['pr_auc']:.4f}"
            )
        if wait >= patience:
            print(f"  [{model_name}] early stopping at epoch {epoch} (best epoch {best_epoch})")
            break

    train_time = time.perf_counter() - start

    if best_state is None:
        raise RuntimeError("Training produced no checkpoint")
    model.load_state_dict(best_state)

    # ---- inference timing (average of 3 full forward passes) -------------
    model.eval()
    timings = []
    with torch.no_grad():
        for _ in range(3):
            t0 = time.perf_counter()
            model(graph.x, graph.edge_index)
            timings.append(time.perf_counter() - t0)
    inference_time = float(np.mean(timings))

    test_metrics, test_prob = evaluate_split(model, graph, graph.test_mask)
    val_metrics, _ = evaluate_split(model, graph, graph.val_mask)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint_path = MODELS_DIR / f"{run_name}.pt"
    torch.save(
        {
            "state_dict": best_state,
            "model_name": run_name,
            "in_channels": int(graph.x.size(1)),
            "hidden_channels": hidden_channels,
            "num_layers": num_layers,
            "dropout": dropout,
            "edge_set": edge_set,
            "feature_set": feature_set,
            "feature_mean": norm["mean"],
            "feature_std": norm["std"],
            "best_epoch": best_epoch,
            "seed": seed,
        },
        checkpoint_path,
    )

    y_test = graph.y[graph.test_mask].cpu().numpy()
    payload = {
        "model": run_name,
        "kind": "gnn",
        "metrics": test_metrics,
        "val_metrics": val_metrics,
        "train_time_s": round(train_time, 3),
        "inference_time_s": round(inference_time, 6),
        # seconds required to score 1,000 nodes (full-graph pass / N * 1000)
        "inference_time_s_per_1k": round(inference_time * 1000 / max(len(graph.x), 1), 6),
        "best_epoch": best_epoch,
        "epochs_run": len(history["train_loss"]),
        "edge_set": edge_set,
        "feature_set": feature_set,
        "setting": "transductive",
        "hyperparameters": {
            "lr": lr,
            "weight_decay": weight_decay,
            "hidden_channels": hidden_channels,
            "num_layers": num_layers,
            "dropout": dropout,
            "patience": patience,
            "class_weights": [round(float(w), 3) for w in weights.tolist()],
        },
        "y_true": y_test.tolist(),
        "y_prob": [round(float(p), 6) for p in test_prob],
        "seed": seed,
    }
    save_metrics(payload, run_name)
    history_path = MODELS_DIR.parent / "metrics" / f"history_{run_name}.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(
        f"[{model_name}] test metrics: "
        f"pr_auc={test_metrics['pr_auc']:.4f} "
        f"roc_auc={test_metrics['roc_auc']:.4f} "
        f"f1={test_metrics['f1']:.4f} "
        f"(train {train_time:.1f}s, best epoch {best_epoch})"
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a GNN on the transaction graph.")
    parser.add_argument("--model", choices=["gcn", "graphsage", "both"], default="both")
    parser.add_argument("--edge-set", choices=["horizon", "full"], default="horizon")
    parser.add_argument(
        "--feature-set",
        choices=["full", "past"],
        default="full",
        help="full = all 166 features, past = leakage-reduced subset",
    )
    parser.add_argument("--epochs", type=int, default=TRAINING_DEFAULTS["epochs"])
    parser.add_argument("--patience", type=int, default=TRAINING_DEFAULTS["patience"])
    parser.add_argument("--hidden", type=int, default=TRAINING_DEFAULTS["hidden_channels"])
    parser.add_argument("--layers", type=int, default=TRAINING_DEFAULTS["num_layers"])
    parser.add_argument("--dropout", type=float, default=TRAINING_DEFAULTS["dropout"])
    parser.add_argument("--lr", type=float, default=TRAINING_DEFAULTS["lr"])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args(argv)

    names = ["gcn", "graphsage"] if args.model == "both" else [args.model]
    for name in names:
        print(f"[gnn] training {name} ...")
        train_gnn(
            name,
            edge_set=args.edge_set,
            feature_set=args.feature_set,
            epochs=args.epochs,
            patience=args.patience,
            lr=args.lr,
            hidden_channels=args.hidden,
            num_layers=args.layers,
            dropout=args.dropout,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
