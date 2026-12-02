"""Week 9 Phase 5: Class-Conditioned Tri-State Trust Gating for Hybrid Temporal V2X FL."""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.hybrid_temporal_model import (
    HybridTemporalV2XModel,
    apply_hybrid_delta,
    clone_hybrid_model,
)


def compute_eb_radius(z_samples: torch.Tensor, num_clients: int, delta: float) -> float:
    n = len(z_samples)
    if n <= 1:
        return 1.0
    var_hat = float(torch.var(z_samples, unbiased=True).item())
    log_term = math.log((4.0 * max(1, num_clients)) / max(1e-9, delta))
    return math.sqrt((2.0 * var_hat * log_term) / n) + (7.0 * log_term) / (3.0 * (n - 1))


def head_delta_norm(d_head: Dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(torch.sum(v * v).item()) for v in d_head.values()))


def clip_tensor_dict(d: Dict[str, torch.Tensor], tau: float) -> Dict[str, torch.Tensor]:
    norm = math.sqrt(sum(float(torch.sum(v * v).item()) for v in d.values()))
    if norm <= tau or norm == 0.0:
        return {k: v.clone() for k, v in d.items()}
    scale = tau / norm
    return {k: v * scale for k, v in d.items()}


def eval_ovr_head_evidence(
    base_model: HybridTemporalV2XModel,
    cand_model: HybridTemporalV2XModel,
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    class_c: int,
    num_clients: int,
    delta: float,
    l_max: float = 2.0,
) -> Tuple[float, float, float, float]:
    """Compute (z_pos, z_neg, eb_rad_pos, eb_rad_neg) on OvR head c."""
    if len(x_pos) == 0:
        return 0.0, 0.0, 1.0, 1.0
    base_model.eval()
    cand_model.eval()
    with torch.no_grad():
        xp = torch.tensor(x_pos, dtype=torch.float32)
        lp_b = F.binary_cross_entropy_with_logits(
            base_model.forward_all(xp)["ovr_logits"][:, class_c - 1],
            torch.ones(len(xp)),
            reduction="none",
        )
        lp_c = F.binary_cross_entropy_with_logits(
            cand_model.forward_all(xp)["ovr_logits"][:, class_c - 1],
            torch.ones(len(xp)),
            reduction="none",
        )
        zp = torch.clamp((lp_b - lp_c) / l_max, -1.0, 1.0)
        rp = compute_eb_radius(zp, num_clients, delta)

        if x_neg is not None and len(x_neg) > 0:
            xn = torch.tensor(x_neg, dtype=torch.float32)
            ln_b = F.binary_cross_entropy_with_logits(
                base_model.forward_all(xn)["ovr_logits"][:, class_c - 1],
                torch.zeros(len(xn)),
                reduction="none",
            )
            ln_c = F.binary_cross_entropy_with_logits(
                cand_model.forward_all(xn)["ovr_logits"][:, class_c - 1],
                torch.zeros(len(xn)),
                reduction="none",
            )
            zn = torch.clamp((ln_b - ln_c) / l_max, -1.0, 1.0)
            rn = compute_eb_radius(zn, num_clients, delta)
            return float(zp.mean().item()), float(zn.mean().item()), rp, rn
        return float(zp.mean().item()), 0.0, rp, 0.0


class HybridTrustGateManager:
    """Class-conditioned tri-state trust gating (POSITIVE / NEGATIVE / INSUFFICIENT)."""

    def __init__(
        self,
        num_clients: int,
        num_attack_classes: int = 19,
        gate_mode: str = "hybrid_tri_state",
        tau_conf: float = 0.05,
        neg_tol: float = 0.05,
        delta: float = 0.05,
        min_support: int = 10,
        eps_update: float = 1e-6,
    ):
        self.K = num_clients
        self.C = num_attack_classes
        self.gate_mode = gate_mode
        self.tau_conf = tau_conf
        self.neg_tol = neg_tol
        self.delta = delta
        self.min_support = min_support
        self.eps_update = eps_update

    def estimate_trust(
        self,
        global_model: HybridTemporalV2XModel,
        client_deltas: List[Tuple[Dict, Dict, Dict]],
        dref_x: np.ndarray,
        dref_y: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, Dict[str, int], np.ndarray]:
        """Return alpha[K, C], tri-state summary counts, and raw_scores[K, C]."""
        alpha = np.zeros((self.K, self.C), dtype=np.float64)
        raw_scores = np.zeros((self.K, self.C), dtype=np.float64)
        state_counts = {"POSITIVE": 0, "NEGATIVE": 0, "INSUFFICIENT": 0}

        zero_bb = {k: torch.zeros_like(v) for k, v in global_model.backbone.state_dict().items()}
        zero_sm = {k: torch.zeros_like(v) for k, v in global_model.softmax_head.state_dict().items()}

        for c in range(1, self.C + 1):
            pos_mask = dref_y == c
            x_pos = dref_x[pos_mask]
            n_c = len(x_pos)

            # Sample competing negatives: mix of Normal (0) and other attack classes (!= c)
            neg_idx_0 = np.where(dref_y == 0)[0]
            neg_idx_other = np.where((dref_y != 0) & (dref_y != c))[0]
            if self.gate_mode == "hybrid_tri_state":
                n_half = max(1, min(len(x_pos), 100) // 2)
                sel_0 = rng.choice(neg_idx_0, size=min(n_half, len(neg_idx_0)), replace=False) if len(neg_idx_0) > 0 else np.array([], dtype=int)
                sel_o = rng.choice(neg_idx_other, size=min(n_half, len(neg_idx_other)), replace=False) if len(neg_idx_other) > 0 else np.array([], dtype=int)
                neg_idx = np.concatenate([sel_0, sel_o]).astype(int)
                x_neg = dref_x[neg_idx] if len(neg_idx) > 0 else np.empty((0,) + dref_x.shape[1:], dtype=np.float32)
            else:
                x_neg = dref_x[neg_idx_0[: max(1, len(x_pos))]] if len(neg_idx_0) > 0 else np.empty((0,) + dref_x.shape[1:], dtype=np.float32)

            active = np.zeros(self.K, dtype=bool)
            for i in range(self.K):
                _, _, d_ovr_i = client_deltas[i]
                if head_delta_norm(d_ovr_i[c]) > self.eps_update:
                    active[i] = True

            if self.gate_mode == "none":
                if active.sum() > 0:
                    alpha[active, c - 1] = 1.0 / active.sum()
                continue

            if n_c < self.min_support:
                state_counts["INSUFFICIENT"] += int(active.sum())
                if self.gate_mode == "hybrid_tri_state" and active.sum() > 0:
                    alpha[active, c - 1] = 1.0 / active.sum()
                continue

            pos_u = np.zeros(self.K, dtype=np.float64)
            non_neg = np.zeros(self.K, dtype=bool)

            for i in range(self.K):
                if not active[i]:
                    continue
                _, _, d_ovr_i = client_deltas[i]
                cand_i = apply_hybrid_delta(global_model, zero_bb, zero_sm, d_ovr_i)
                zp, zn, rp, rn = eval_ovr_head_evidence(
                    global_model, cand_i, x_pos, x_neg, c, self.K, self.delta
                )
                bal = 0.5 * (zp + zn)
                raw_scores[i, c - 1] = bal

                if self.gate_mode == "hard_dual_w7":
                    if (zp > self.tau_conf * rp) and (zn >= -self.tau_conf * rn):
                        pos_u[i] = max(0.0, min(zp, bal) - self.tau_conf * rp)
                        state_counts["POSITIVE"] += 1
                    else:
                        state_counts["NEGATIVE"] += 1
                elif self.gate_mode == "soft_dual_w8":
                    if (bal > self.tau_conf * rp) and (zn >= -self.neg_tol):
                        pos_u[i] = max(0.0, bal - self.tau_conf * rp)
                        state_counts["POSITIVE"] += 1
                    else:
                        state_counts["NEGATIVE"] += 1
                elif self.gate_mode == "hybrid_tri_state":
                    # Explicit tri-state: NEGATIVE if zn < -neg_tol or zp < -neg_tol
                    if (zn < -self.neg_tol) or (zp < -self.neg_tol):
                        state_counts["NEGATIVE"] += 1
                    elif (bal > self.tau_conf * rp) and (zn >= -self.neg_tol):
                        pos_u[i] = max(0.0, bal - self.tau_conf * rp)
                        non_neg[i] = True
                        state_counts["POSITIVE"] += 1
                    else:
                        # Uncertain / insufficient statistical margin, NOT negative
                        non_neg[i] = True
                        state_counts["INSUFFICIENT"] += 1
                else:
                    raise ValueError(f"Unknown gate_mode: {self.gate_mode}")

            if pos_u.sum() > 0.0:
                alpha[:, c - 1] = pos_u / pos_u.sum()
            elif self.gate_mode == "hybrid_tri_state" and non_neg.sum() > 0:
                # Preserve non-harmful honest updates when evidence is insufficient rather than negative
                alpha[non_neg, c - 1] = 1.0 / non_neg.sum()
            else:
                alpha[:, c - 1] = 0.0

        return alpha, state_counts, raw_scores

