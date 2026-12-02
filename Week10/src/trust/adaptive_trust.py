"""Week 10 Phase 4: Adaptive Five-Regime / Three-Outcome Class-Conditioned Trust Gate."""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from models.hybrid_temporal_model import HybridTemporalV2XModel, apply_hybrid_delta


def compute_eb_radius(z_samples: torch.Tensor, num_clients: int, delta: float) -> float:
    n = len(z_samples)
    if n <= 1:
        return 1.0
    var_hat = float(torch.var(z_samples, unbiased=True).item())
    log_term = math.log((4.0 * max(1, num_clients)) / max(1e-9, delta))
    return math.sqrt((2.0 * var_hat * log_term) / n) + (7.0 * log_term) / (3.0 * (n - 1))


def head_delta_norm(d_head: Dict[str, torch.Tensor]) -> float:
    return math.sqrt(sum(float(torch.sum(v * v).item()) for v in d_head.values()))


def eval_ovr_evidence(
    base_model: HybridTemporalV2XModel,
    cand_model: HybridTemporalV2XModel,
    x_pos: np.ndarray,
    x_neg: np.ndarray,
    class_c: int,
    num_clients: int,
    delta: float,
    l_max: float = 2.0,
) -> Tuple[float, float, float, float]:
    if len(x_pos) == 0:
        return 0.0, 0.0, 1.0, 1.0
    base_model.eval()
    cand_model.eval()
    with torch.no_grad():
        xp = torch.tensor(x_pos, dtype=torch.float32)
        lp_b = F.binary_cross_entropy_with_logits(
            base_model.forward_all(xp)["ovr_logits"][:, class_c - 1], torch.ones(len(xp)), reduction="none"
        )
        lp_c = F.binary_cross_entropy_with_logits(
            cand_model.forward_all(xp)["ovr_logits"][:, class_c - 1], torch.ones(len(xp)), reduction="none"
        )
        zp = torch.clamp((lp_b - lp_c) / l_max, -1.0, 1.0)
        rp = compute_eb_radius(zp, num_clients, delta)

        if x_neg is not None and len(x_neg) > 0:
            xn = torch.tensor(x_neg, dtype=torch.float32)
            ln_b = F.binary_cross_entropy_with_logits(
                base_model.forward_all(xn)["ovr_logits"][:, class_c - 1], torch.zeros(len(xn)), reduction="none"
            )
            ln_c = F.binary_cross_entropy_with_logits(
                cand_model.forward_all(xn)["ovr_logits"][:, class_c - 1], torch.zeros(len(xn)), reduction="none"
            )
            zn = torch.clamp((ln_b - ln_c) / l_max, -1.0, 1.0)
            rn = compute_eb_radius(zn, num_clients, delta)
            return float(zp.mean().item()), float(zn.mean().item()), rp, rn
        return float(zp.mean().item()), 0.0, rp, 0.0


class AdaptiveThreeStateTrustManager:
    """Pre-specified 5-regime / 3-outcome (ACCEPT / DOWNWEIGHT / REJECT) class-conditioned trust."""

    def __init__(
        self,
        num_clients: int,
        num_attack_classes: int = 19,
        mode: str = "adaptive_3state",
        tau_conf: float = 0.05,
        neg_soft: float = 0.05,
        neg_hard: float = 0.15,
        w_weak_pos: float = 0.15,
        w_insuff: float = 0.10,
        w_weak_neg: float = 0.02,
        ema_beta: float = 0.3,
        min_support: int = 8,
        delta: float = 0.05,
        eps_update: float = 1e-6,
    ):
        self.K = num_clients
        self.C = num_attack_classes
        self.mode = mode
        self.tau_conf = tau_conf
        self.neg_soft = neg_soft
        self.neg_hard = neg_hard
        self.w_weak_pos = w_weak_pos
        self.w_insuff = w_insuff
        self.w_weak_neg = w_weak_neg
        self.ema_beta = ema_beta
        self.min_support = min_support
        self.delta = delta
        self.eps_update = eps_update
        self.ema_scores = np.zeros((num_clients, num_attack_classes), dtype=np.float64)
        self.round_idx = 0

    def estimate_trust(
        self,
        global_model: HybridTemporalV2XModel,
        client_deltas: List[Tuple[Dict, Dict, Dict]],
        dref_x: np.ndarray,
        dref_y: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, Dict[str, int], np.ndarray]:
        self.round_idx += 1
        alpha = np.zeros((self.K, self.C), dtype=np.float64)
        raw_scores = np.zeros((self.K, self.C), dtype=np.float64)
        outcomes = {"ACCEPT": 0, "DOWNWEIGHT": 0, "REJECT": 0, "INSUFFICIENT": 0}

        zero_bb = {k: torch.zeros_like(v) for k, v in global_model.backbone.state_dict().items()}
        zero_sm = {k: torch.zeros_like(v) for k, v in global_model.softmax_head.state_dict().items()}

        for c in range(1, self.C + 1):
            x_pos = dref_x[dref_y == c]
            n_c = len(x_pos)

            neg_idx_0 = np.where(dref_y == 0)[0]
            neg_idx_o = np.where((dref_y != 0) & (dref_y != c))[0]
            n_half = max(1, min(max(1, n_c), 80) // 2)
            sel_0 = rng.choice(neg_idx_0, size=min(n_half, len(neg_idx_0)), replace=False) if len(neg_idx_0) > 0 else np.array([], dtype=int)
            sel_o = rng.choice(neg_idx_o, size=min(n_half, len(neg_idx_o)), replace=False) if len(neg_idx_o) > 0 else np.array([], dtype=int)
            neg_idx = np.concatenate([sel_0, sel_o]).astype(int)
            x_neg = dref_x[neg_idx] if len(neg_idx) > 0 else np.empty((0,) + dref_x.shape[1:], dtype=np.float32)

            active = np.array([
                head_delta_norm(client_deltas[i][2][c]) > self.eps_update for i in range(self.K)
            ], dtype=bool)
            if not active.any():
                continue

            if self.mode == "none":
                alpha[active, c - 1] = 1.0 / active.sum()
                outcomes["ACCEPT"] += int(active.sum())
                continue

            if n_c < self.min_support:
                outcomes["INSUFFICIENT"] += int(active.sum())
                if self.mode in ("adaptive_3state", "adaptive_no_neg", "adaptive_no_pos"):
                    # Downweight uniformly instead of freezing on low support
                    alpha[active, c - 1] = 1.0 / active.sum()
                    outcomes["DOWNWEIGHT"] += int(active.sum())
                continue

            weights_c = np.zeros(self.K, dtype=np.float64)
            for i in range(self.K):
                if not active[i]:
                    continue
                cand_i = apply_hybrid_delta(global_model, zero_bb, zero_sm, client_deltas[i][2])
                zp, zn, rp, _ = eval_ovr_evidence(global_model, cand_i, x_pos, x_neg, c, self.K, self.delta)
                bal = 0.5 * (zp + zn)
                if self.round_idx == 1:
                    self.ema_scores[i, c - 1] = bal
                else:
                    self.ema_scores[i, c - 1] = self.ema_beta * self.ema_scores[i, c - 1] + (1.0 - self.ema_beta) * bal
                s_use = self.ema_scores[i, c - 1] if self.mode == "adaptive_3state" else bal
                raw_scores[i, c - 1] = s_use

                if self.mode == "binary_w9":
                    if (zn < -self.neg_soft) or (zp < -self.neg_soft):
                        outcomes["REJECT"] += 1
                    elif bal > self.tau_conf * rp:
                        weights_c[i] = max(0.0, bal - self.tau_conf * rp)
                        outcomes["ACCEPT"] += 1
                    else:
                        outcomes["INSUFFICIENT"] += 1
                elif self.mode == "adaptive_no_neg":
                    weights_c[i] = max(self.w_insuff, bal - self.tau_conf * rp + self.w_weak_pos)
                    outcomes["ACCEPT" if bal > self.tau_conf * rp else "DOWNWEIGHT"] += 1
                elif self.mode == "adaptive_no_pos":
                    if (zn < -self.neg_hard) or (zp < -self.neg_hard):
                        outcomes["REJECT"] += 1
                    else:
                        weights_c[i] = 1.0
                        outcomes["ACCEPT"] += 1
                else:
                    # 5-regime / 3-outcome adaptive_3state
                    if (zn < -self.neg_hard) or (zp < -self.neg_hard):
                        # Strong negative evidence -> REJECT
                        weights_c[i] = 0.0
                        outcomes["REJECT"] += 1
                    elif (zn < -self.neg_soft) or (zp < -self.neg_soft):
                        # Weak negative evidence (non-IID boundary shift) -> DOWNWEIGHT
                        weights_c[i] = self.w_weak_neg
                        outcomes["DOWNWEIGHT"] += 1
                    elif s_use > self.tau_conf * rp:
                        # Strong positive evidence -> ACCEPT
                        weights_c[i] = (s_use - self.tau_conf * rp) + self.w_weak_pos
                        outcomes["ACCEPT"] += 1
                    elif s_use > 0.0:
                        # Weak positive evidence -> ACCEPT/DOWNWEIGHT (never zeroed by top client)
                        weights_c[i] = self.w_weak_pos
                        outcomes["ACCEPT"] += 1
                    else:
                        # Insufficient evidence -> DOWNWEIGHT
                        weights_c[i] = self.w_insuff
                        outcomes["INSUFFICIENT"] += 1
                        outcomes["DOWNWEIGHT"] += 1

            if weights_c.sum() > 0.0:
                alpha[:, c - 1] = weights_c / weights_c.sum()

        return alpha, outcomes, raw_scores
