"""Global scalar trust baselines: Global Reputation FL and FLTrust."""

from typing import Dict, List, Tuple

import numpy as np
import torch

from models.ovr_model import OvRV2XModel, apply_delta
from trust.trust_framework import compute_per_class_recall


class GlobalReputationAggregator:
    """EMA reputation R_i^t = lambda * R_i^{t-1} + (1 - lambda) * u_i^t without per-round veto."""

    def __init__(self, num_clients: int, lam: float = 0.8):
        self.K = num_clients
        self.lam = lam
        self.rep = np.full(num_clients, 0.5, dtype=np.float64)

    def step_weights(
        self,
        global_model: OvRV2XModel,
        client_deltas: List[Tuple[Dict, Dict]],
        d_ref: Dict[int, Tuple[np.ndarray, np.ndarray]],
    ) -> np.ndarray:
        scores = np.zeros(self.K, dtype=np.float64)
        valid_c = [c for c in d_ref if len(d_ref[c][0]) > 0]
        if not valid_c:
            return np.full(self.K, 1.0 / self.K)

        base_mean = np.mean([compute_per_class_recall(global_model, d_ref[c][0], c) for c in valid_c])
        for i, (d_phi, d_heads) in enumerate(client_deltas):
            cand = apply_delta(global_model, d_phi, d_heads)
            cand_mean = np.mean([compute_per_class_recall(cand, d_ref[c][0], c) for c in valid_c])
            # Map recall delta in [-1, 1] to u_i^t in [0, 1]
            u_i = float(np.clip(0.5 + 0.5 * (cand_mean - base_mean), 0.0, 1.0))
            self.rep[i] = self.lam * self.rep[i] + (1.0 - self.lam) * u_i
            scores[i] = self.rep[i]

        if scores.sum() <= 0.0:
            return np.full(self.K, 1.0 / self.K)
        return scores / scores.sum()


def aggregate_fltrust(
    global_model: OvRV2XModel,
    client_deltas: List[Tuple[Dict, Dict]],
    d_ref: Dict[int, Tuple[np.ndarray, np.ndarray]],
    lr: float = 0.005,
    d_root_full: Tuple[np.ndarray, np.ndarray] = None,
) -> Tuple[Dict, Dict]:
    """FLTrust (Cao et al., NDSS 2021): global ReLU-cosine trust + magnitude normalization."""
    from models.ovr_model import compute_delta, compute_ovr_loss

    if d_root_full is not None and len(d_root_full[0]) > 0:
        x_root = torch.tensor(d_root_full[0], dtype=torch.float32)
        y_root = torch.tensor(d_root_full[1], dtype=torch.long)
    else:
        xs = [d_ref[c][0] for c in d_ref if len(d_ref[c][0]) > 0]
        ys = [d_ref[c][1] for c in d_ref if len(d_ref[c][1]) > 0]
        if not xs:
            return client_deltas[0]
        x_root = torch.tensor(np.concatenate(xs, axis=0), dtype=torch.float32)
        y_root = torch.tensor(np.concatenate(ys, axis=0), dtype=torch.long)

    # Server update g_0 on root dataset
    srv_model = apply_delta(
        global_model,
        {k: torch.zeros_like(v) for k, v in global_model.backbone.state_dict().items()},
        {c: {k: torch.zeros_like(v) for k, v in global_model.heads[c - 1].state_dict().items()} for c in range(1, global_model.num_classes + 1)},
    )
    srv_model.train()
    opt = torch.optim.Adam(srv_model.parameters(), lr=lr)
    for _ in range(2):
        opt.zero_grad()
        loss = compute_ovr_loss(srv_model.forward_logits(x_root), y_root)
        loss.backward()
        opt.step()
    g0_phi, g0_heads = compute_delta(srv_model, global_model)

    def _flatten(d_phi, d_heads):
        vecs = [v.reshape(-1) for v in d_phi.values()]
        for c in sorted(d_heads):
            vecs.extend(v.reshape(-1) for v in d_heads[c].values())
        return torch.cat(vecs)

    v0 = _flatten(g0_phi, g0_heads)
    n0 = torch.norm(v0) + 1e-12

    K = len(client_deltas)
    ts = np.zeros(K, dtype=np.float64)
    scales = np.ones(K, dtype=np.float64)
    for i, (d_phi, d_heads) in enumerate(client_deltas):
        vi = _flatten(d_phi, d_heads)
        ni = torch.norm(vi) + 1e-12
        cos_sim = float(torch.dot(vi, v0).item() / (ni.item() * n0.item()))
        ts[i] = max(0.0, cos_sim)
        scales[i] = float(n0.item() / ni.item())

    if ts.sum() <= 0.0:
        weights = np.full(K, 1.0 / K)
    else:
        weights = ts / ts.sum()

    d_phi_agg = {k: torch.zeros_like(v) for k, v in g0_phi.items()}
    d_heads_agg = {c: {k: torch.zeros_like(v) for k, v in g0_heads[c].items()} for c in g0_heads}
    for i, (d_phi, d_heads) in enumerate(client_deltas):
        w = float(weights[i] * scales[i])
        for k in d_phi_agg:
            d_phi_agg[k] += w * d_phi[k]
        for c in d_heads_agg:
            for k in d_heads_agg[c]:
                d_heads_agg[c][k] += w * d_heads[c][k]
    return d_phi_agg, d_heads_agg

