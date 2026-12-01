"""Phase 4 & Module D: Federated Learning Core, Aggregation Rules, and Metrics."""

from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from data.veremi_pipeline import BSMDataset, FEATURE_COLS, SplitData
from models.ovr_model import OvRV2XModel, apply_delta, compute_delta, compute_ovr_loss
from trust.trust_framework import clip_backbone_update


def partition_rsus_dirichlet(split_data: SplitData, num_clients: int, alpha_dir: float, seed: int) -> List[BSMDataset]:
    """Partition train_df across K RSUs with Dirichlet non-IID class proportions."""
    rng = np.random.default_rng(seed)
    df = split_data.train_df
    x_all = ((df[FEATURE_COLS].to_numpy(dtype=np.float32) - split_data.feature_mean) / split_data.feature_std)
    y_all = df["attackType"].to_numpy(dtype=np.int64)

    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    for cls in np.unique(y_all):
        idx_cls = np.where(y_all == cls)[0]
        rng.shuffle(idx_cls)
        probs = rng.dirichlet(np.full(num_clients, alpha_dir))
        counts = (probs * len(idx_cls)).astype(int)
        # Distribute remainder
        for r in range(len(idx_cls) - counts.sum()):
            counts[r % num_clients] += 1
        start = 0
        for k in range(num_clients):
            client_indices[k].extend(idx_cls[start:start + counts[k]].tolist())
            start += counts[k]

    datasets = []
    for k in range(num_clients):
        idxs = client_indices[k]
        if len(idxs) == 0:
            idxs = [0]
        datasets.append(BSMDataset(x_all[idxs], y_all[idxs]))
    return datasets


def train_local_rsu(
    global_model: OvRV2XModel,
    dataset: BSMDataset,
    epochs: int,
    batch_size: int,
    lr: float,
) -> Tuple[Dict, Dict]:
    """Run local SGD on an RSU and return decomposed delta (d_phi, d_heads)."""
    local_model = apply_delta(
        global_model,
        {k: torch.zeros_like(v) for k, v in global_model.backbone.state_dict().items()},
        {c: {k: torch.zeros_like(v) for k, v in global_model.heads[c - 1].state_dict().items()} for c in range(1, global_model.num_classes + 1)},
    )
    local_model.train()
    opt = torch.optim.Adam(local_model.parameters(), lr=lr)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            logits = local_model.forward_logits(xb)
            loss = compute_ovr_loss(logits, yb)
            loss.backward()
            opt.step()

    return compute_delta(local_model, global_model)


def aggregate_fedavg(client_deltas: List[Tuple[Dict, Dict]], weights: np.ndarray = None) -> Tuple[Dict, Dict]:
    """Standard FedAvg aggregation across backbone and all heads."""
    K = len(client_deltas)
    if weights is None:
        weights = np.full(K, 1.0 / K)

    d_phi_agg = {k: torch.zeros_like(v) for k, v in client_deltas[0][0].items()}
    d_heads_agg = {
        c: {k: torch.zeros_like(v) for k, v in client_deltas[0][1][c].items()}
        for c in client_deltas[0][1]
    }
    for i, (d_phi, d_heads) in enumerate(client_deltas):
        w = float(weights[i])
        for k in d_phi_agg:
            d_phi_agg[k] += w * d_phi[k]
        for c in d_heads_agg:
            for k in d_heads_agg[c]:
                d_heads_agg[c][k] += w * d_heads[c][k]
    return d_phi_agg, d_heads_agg


def aggregate_class_conditioned(
    client_deltas: List[Tuple[Dict, Dict]],
    alpha: np.ndarray,
    tau_clip: float,
    backbone_agg: str = "uniform_clipped",
) -> Tuple[Dict, Dict]:
    """Module D: Norm-clipped backbone + per-head class-conditioned aggregation."""
    K = len(client_deltas)
    clipped_phis = [clip_backbone_update(d_phi, tau_clip) for d_phi, _ in client_deltas]

    d_phi_agg = {k: torch.zeros_like(v) for k, v in clipped_phis[0].items()}
    if backbone_agg == "coord_median":
        for k in d_phi_agg:
            stacked = torch.stack([p[k] for p in clipped_phis], dim=0)
            d_phi_agg[k] = torch.median(stacked, dim=0).values
    else:
        for p in clipped_phis:
            for k in d_phi_agg:
                d_phi_agg[k] += (1.0 / K) * p[k]

    d_heads_agg = {
        c: {k: torch.zeros_like(v) for k, v in client_deltas[0][1][c].items()}
        for c in client_deltas[0][1]
    }
    for c in d_heads_agg:
        for i, (_, d_heads) in enumerate(client_deltas):
            w_ic = float(alpha[i, c - 1])
            if w_ic > 0.0:
                for k in d_heads_agg[c]:
                    d_heads_agg[c][k] += w_ic * d_heads[c][k]

    return d_phi_agg, d_heads_agg


def evaluate_on_test(model: OvRV2XModel, split_data: SplitData) -> Dict[str, object]:
    """Evaluate overall accuracy, macro-F1, per-class recall, and worst-class recall on held-out test set."""
    df = split_data.test_df
    x_test = ((df[FEATURE_COLS].to_numpy(dtype=np.float32) - split_data.feature_mean) / split_data.feature_std)
    y_test = df["attackType"].to_numpy(dtype=np.int64)

    model.eval()
    with torch.no_grad():
        preds = model.predict_classes(torch.tensor(x_test, dtype=torch.float32)).numpy()

    labels = list(range(model.num_classes + 1))
    precisions = precision_score(y_test, preds, labels=labels, average=None, zero_division=0)
    recalls = recall_score(y_test, preds, labels=labels, average=None, zero_division=0)
    attack_recalls = recalls[1:]  # misbehavior classes 1..C
    return {
        "overall_acc": float(accuracy_score(y_test, preds)),
        "macro_f1": float(f1_score(y_test, preds, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_test, preds, labels=labels, average="weighted", zero_division=0)),
        "worst_class_recall": float(np.min(attack_recalls)),
        "per_class_precision": {int(c): float(precisions[c]) for c in labels},
        "per_class_recall": {int(c): float(recalls[c]) for c in labels},
        "confusion_matrix": confusion_matrix(y_test, preds, labels=labels).tolist(),
    }

