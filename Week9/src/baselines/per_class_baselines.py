"""Week 5 Baselines: FLShield (S&P'24), BaFFLe (ICDCS'21), and LFighter (Sci.Rep.'25)."""

from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

from models.ovr_model import OvRV2XModel, apply_delta


def _per_class_bce_loss(model: OvRV2XModel, x_c: np.ndarray, class_c: int) -> float:
    if len(x_c) == 0:
        return 0.0
    model.eval()
    bce = nn.BCEWithLogitsLoss()
    with torch.no_grad():
        xt = torch.tensor(x_c, dtype=torch.float32)
        logits = model.forward_logits(xt)[:, class_c - 1]
        targets = torch.ones_like(logits)
        return float(bce(logits, targets).item())


def aggregate_flshield(
    global_model: OvRV2XModel,
    client_deltas: List[Tuple[Dict, Dict]],
    d_ref: Dict[int, Tuple[np.ndarray, np.ndarray]],
    trim_fraction: float = 0.3,
) -> Tuple[Dict, Dict, np.ndarray]:
    """FLShield-adapted (Kabir et al., IEEE S&P 2024): global client filtering via min LIPC.

    Deviation from original paper: uses server-side D_ref instead of client-side validators.
    """
    K = len(client_deltas)
    valid_c = [c for c in d_ref if len(d_ref[c][0]) > 0]
    if not valid_c:
        weights = np.full(K, 1.0 / K)
        return _weighted_agg(client_deltas, weights), weights

    base_losses = {c: _per_class_bce_loss(global_model, d_ref[c][0], c) for c in valid_c}
    min_lipc = np.zeros(K, dtype=np.float64)

    for i, (d_phi, d_heads) in enumerate(client_deltas):
        cand = apply_delta(global_model, d_phi, d_heads)
        # LIPC: loss reduction (base - cand) per class; negative means harmful
        lipcs = [base_losses[c] - _per_class_bce_loss(cand, d_ref[c][0], c) for c in valid_c]
        min_lipc[i] = min(lipcs)

    # Filter out bottom trim_fraction clients by min-LIPC
    n_keep = max(1, int(round(K * (1.0 - trim_fraction))))
    keep_idx = np.argsort(min_lipc)[-n_keep:]
    weights = np.zeros(K, dtype=np.float64)
    weights[keep_idx] = 1.0 / len(keep_idx)
    d_phi_agg, d_heads_agg = _weighted_agg(client_deltas, weights)
    return d_phi_agg, d_heads_agg, weights


class BaFFLeAggregator:
    """BaFFLe-adapted (Andreina et al., ICDCS 2021): per-class error-rate round veto."""

    def __init__(self, num_classes: int, window: int = 3, error_tol: float = 0.15):
        self.C = num_classes
        self.window = window
        self.error_tol = error_tol
        self.err_history: List[Dict[int, float]] = []

    def validate_and_aggregate(
        self,
        global_model: OvRV2XModel,
        client_deltas: List[Tuple[Dict, Dict]],
        d_ref: Dict[int, Tuple[np.ndarray, np.ndarray]],
    ) -> Tuple[Dict, Dict, bool]:
        """Average client deltas, then accept/reject round based on per-class error delta."""
        K = len(client_deltas)
        weights = np.full(K, 1.0 / K)
        d_phi_agg, d_heads_agg = _weighted_agg(client_deltas, weights)
        cand = apply_delta(global_model, d_phi_agg, d_heads_agg)

        curr_err = {}
        for c in range(1, self.C + 1):
            x_c = d_ref.get(c, (np.empty((0, 1)),))[0]
            if len(x_c) == 0:
                continue
            cand.eval()
            with torch.no_grad():
                preds = cand.predict_ovr_binary(torch.tensor(x_c, dtype=torch.float32), c)
                curr_err[c] = 1.0 - float(preds.float().mean().item())

        rejected = False
        if len(self.err_history) >= 1:
            hist = self.err_history[-self.window:]
            for c, err in curr_err.items():
                prev_errs = [h[c] for h in hist if c in h]
                if prev_errs and (err - float(np.mean(prev_errs))) > self.error_tol:
                    rejected = True
                    break

        if not rejected:
            self.err_history.append(curr_err)
        return d_phi_agg, d_heads_agg, rejected


def aggregate_lfighter(
    client_deltas: List[Tuple[Dict, Dict]],
) -> Tuple[Dict, Dict, np.ndarray]:
    """LFighter-adapted (Ma et al., Sci. Rep. 2025): output-layer weight gradient clustering.

    Extracts concatenated head weight deltas (excluding biases), runs 2-cluster KMeans,
    and keeps the larger cluster (or higher cosine-density cluster on ties).
    """
    K = len(client_deltas)
    if K < 3:
        weights = np.full(K, 1.0 / K)
        return (*_weighted_agg(client_deltas, weights), weights)

    feats = []
    for _, d_heads in client_deltas:
        vecs = [d_heads[c]["weight"].reshape(-1).numpy() for c in sorted(d_heads)]
        v = np.concatenate(vecs)
        norm = np.linalg.norm(v) + 1e-12
        feats.append(v / norm)
    X = np.stack(feats, axis=0)

    km = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X)
    labels = km.labels_
    c0 = np.where(labels == 0)[0]
    c1 = np.where(labels == 1)[0]

    def _density(idxs):
        if len(idxs) <= 1:
            return 0.0
        sub = X[idxs]
        sim = sub @ sub.T
        return float((sim.sum() - len(idxs)) / (len(idxs) * (len(idxs) - 1)))

    if len(c0) > len(c1):
        benign = c0
    elif len(c1) > len(c0):
        benign = c1
    else:
        benign = c0 if _density(c0) >= _density(c1) else c1

    weights = np.zeros(K, dtype=np.float64)
    weights[benign] = 1.0 / len(benign)
    d_phi_agg, d_heads_agg = _weighted_agg(client_deltas, weights)
    return d_phi_agg, d_heads_agg, weights


def _weighted_agg(client_deltas: List[Tuple[Dict, Dict]], weights: np.ndarray) -> Tuple[Dict, Dict]:
    d_phi_agg = {k: torch.zeros_like(v) for k, v in client_deltas[0][0].items()}
    d_heads_agg = {c: {k: torch.zeros_like(v) for k, v in client_deltas[0][1][c].items()} for c in client_deltas[0][1]}
    for i, (d_phi, d_heads) in enumerate(client_deltas):
        w = float(weights[i])
        if w == 0.0:
            continue
        for k in d_phi_agg:
            d_phi_agg[k] += w * d_phi[k]
        for c in d_heads_agg:
            for k in d_heads_agg[c]:
                d_heads_agg[c][k] += w * d_heads[c][k]
    return d_phi_agg, d_heads_agg

