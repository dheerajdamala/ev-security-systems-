"""Modules B, C, and E: Class-Conditioned Validation, Trust Estimation, and Security/Rollback."""

import math
from typing import Dict, List, Tuple

import numpy as np
import torch

from models.ovr_model import OvRV2XModel, apply_delta


def compute_n_min(eps_c: float, gamma_c: float, num_clients: int, delta: float) -> float:
    """Exact factor-32 sample complexity from Proposition 2-Revised."""
    if eps_c >= gamma_c / 4.0:
        return math.inf
    num = 32.0 * math.log((2.0 * num_clients) / delta)
    den = (gamma_c - 4.0 * eps_c) ** 2
    return float(math.ceil(num / den))


def compute_per_class_recall(model: OvRV2XModel, x_c: np.ndarray, class_c: int) -> float:
    """Evaluate one-vs-rest recall of head c on D_c."""
    if len(x_c) == 0:
        return 0.0
    model.eval()
    with torch.no_grad():
        xt = torch.tensor(x_c, dtype=torch.float32)
        preds = model.predict_ovr_binary(xt, class_c)
        return float(preds.float().mean().item())


def compute_head_delta_norm(d_head: Dict[str, torch.Tensor]) -> float:
    """L2 norm of head-c parameter delta."""
    sq = sum(float(torch.sum(v * v).item()) for v in d_head.values())
    return math.sqrt(sq)


def clip_backbone_update(d_phi: Dict[str, torch.Tensor], tau: float) -> Dict[str, torch.Tensor]:
    """Enforce ||Delta_i^phi||_2 <= tau (Proposition 3-Revised)."""
    sq = sum(float(torch.sum(v * v).item()) for v in d_phi.values())
    norm = math.sqrt(sq)
    if norm <= tau or norm == 0.0:
        return {k: v.clone() for k, v in d_phi.items()}
    scale = tau / norm
    return {k: v * scale for k, v in d_phi.items()}


def compute_empirical_bernstein_radius(z_samples: torch.Tensor, num_clients: int, delta: float) -> float:
    """Empirical Bernstein radius (Maurer & Pontil 2009) for bounded loss gains in [-1, 1]."""
    n = len(z_samples)
    if n <= 1:
        return 1.0
    var_hat = float(torch.var(z_samples, unbiased=True).item())
    log_term = math.log((4.0 * num_clients) / delta)
    return math.sqrt((2.0 * var_hat * log_term) / n) + (7.0 * log_term) / (3.0 * (n - 1))


def compute_calibrated_ovr_score(
    base_model: OvRV2XModel,
    cand_model: OvRV2XModel,
    x_c: np.ndarray,
    x_neg: np.ndarray,
    class_c: int,
    num_clients: int,
    delta: float,
    l_max: float = 2.0,
) -> Tuple[float, float, float, float]:
    """Return (z_pos_mean, z_neg_mean, eb_rad_pos, eb_rad_neg) for dual-gate OvR validation."""
    if len(x_c) == 0:
        return 0.0, 0.0, 1.0, 1.0
    base_model.eval()
    cand_model.eval()
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    with torch.no_grad():
        xt = torch.tensor(x_c, dtype=torch.float32)
        l_bp = bce(base_model.forward_logits(xt)[:, class_c - 1], torch.ones(len(xt)))
        l_cp = bce(cand_model.forward_logits(xt)[:, class_c - 1], torch.ones(len(xt)))
        zp = torch.clamp((l_bp - l_cp) / l_max, -1.0, 1.0)
        rad_p = compute_empirical_bernstein_radius(zp, num_clients, delta)

        if x_neg is not None and len(x_neg) > 0:
            xn = torch.tensor(x_neg[:len(x_c)], dtype=torch.float32)
            l_bn = bce(base_model.forward_logits(xn)[:, class_c - 1], torch.zeros(len(xn)))
            l_cn = bce(cand_model.forward_logits(xn)[:, class_c - 1], torch.zeros(len(xn)))
            zn = torch.clamp((l_bn - l_cn) / l_max, -1.0, 1.0)
            rad_n = compute_empirical_bernstein_radius(zn, num_clients, delta)
            return float(zp.mean().item()), float(zn.mean().item()), rad_p, rad_n
        return float(zp.mean().item()), 0.0, rad_p, 0.0


def compute_bounded_loss_gain(
    base_model: OvRV2XModel,
    cand_model: OvRV2XModel,
    x_c: np.ndarray,
    class_c: int,
    l_max: float = 2.0,
    x_neg: np.ndarray = None,
) -> float:
    """Bounded per-sample normalized OvR BCE loss reduction in [-1, 1]."""
    if len(x_c) == 0:
        return 0.0
    base_model.eval()
    cand_model.eval()
    bce = torch.nn.BCEWithLogitsLoss(reduction="none")
    with torch.no_grad():
        xt = torch.tensor(x_c, dtype=torch.float32)
        l_base_pos = bce(base_model.forward_logits(xt)[:, class_c - 1], torch.ones(len(xt)))
        l_cand_pos = bce(cand_model.forward_logits(xt)[:, class_c - 1], torch.ones(len(xt)))
        z_pos = torch.clamp((l_base_pos - l_cand_pos) / l_max, -1.0, 1.0).mean()
        if x_neg is not None and len(x_neg) > 0:
            xn = torch.tensor(x_neg[:len(x_c)], dtype=torch.float32)
            l_base_neg = bce(base_model.forward_logits(xn)[:, class_c - 1], torch.zeros(len(xn)))
            l_cand_neg = bce(cand_model.forward_logits(xn)[:, class_c - 1], torch.zeros(len(xn)))
            z_neg = torch.clamp((l_base_neg - l_cand_neg) / l_max, -1.0, 1.0).mean()
            return float(0.5 * (z_pos + z_neg))
        return float(z_pos.item())


class ClassConditionedTrustManager:
    """Implements Modules B (Validation), C (Trust Estimation), and E (Security/Rollback)."""

    def __init__(self, cfg: Dict, num_clients: int, num_classes: int):
        self.t_cfg = cfg["trust"]
        self.K = num_clients
        self.C = num_classes
        self.delta = self.t_cfg["delta"]
        self.gamma_c = self.t_cfg["gamma_c"]
        self.tau_ret = self.t_cfg["tau_ret"]
        self.eps_upd = self.t_cfg["eps_update"]
        self.tau_clip = self.t_cfg["norm_clip_tau"]
        self.zeta = self.t_cfg["rollback_zeta"]
        self.support_mode = self.t_cfg["support_gate_mode"]
        self.min_support_floor = self.t_cfg["min_support_floor"]
        self.trust_mode = self.t_cfg.get("trust_mode", "candidate_a")

        self.theta_best: OvRV2XModel = None
        self.alpha_history: List[np.ndarray] = []
        self.s_history: List[np.ndarray] = []

    def init_best_checkpoint(self, model: OvRV2XModel) -> None:
        self.theta_best = apply_delta(
            model,
            {k: torch.zeros_like(v) for k, v in model.backbone.state_dict().items()},
            {c: {k: torch.zeros_like(v) for k, v in model.heads[c - 1].state_dict().items()} for c in range(1, self.C + 1)},
        )

    def evaluate_and_estimate_trust(
        self,
        global_model: OvRV2XModel,
        client_deltas: List[Tuple[Dict, Dict]],
        d_ref: Dict[int, Tuple[np.ndarray, np.ndarray]],
        eps_estimates: Dict[int, float],
    ) -> Tuple[np.ndarray, Dict[int, Dict]]:
        """Compute per-head trust matrix alpha[i, c] and per-class diagnostics."""
        alpha = np.zeros((self.K, self.C), dtype=np.float64)
        diagnostics: Dict[int, Dict] = {}

        for c in range(1, self.C + 1):
            x_c, _ = d_ref.get(c, (np.empty((0, 1)), np.empty((0,))))
            n_c = len(x_c)
            eps_c = eps_estimates.get(c, 0.02)
            n_min = compute_n_min(eps_c, self.gamma_c, self.K, self.delta)

            if self.support_mode == "strict_hoeffding":
                status = "VALID" if (n_c >= n_min and eps_c < self.gamma_c / 4.0) else "INSUFFICIENT_EVIDENCE"
            else:
                # smoke_override: allow small-scale smoke execution while logging strict status
                status = "VALID" if (n_c >= self.min_support_floor and eps_c < self.gamma_c / 4.0) else "INSUFFICIENT_EVIDENCE"

            r_curr = compute_per_class_recall(global_model, x_c, c)
            eta_c = math.sqrt((2.0 * math.log((2.0 * self.K) / self.delta)) / max(1, n_c))
            retention_mode = r_curr >= (1.0 - self.gamma_c)

            s_hat = np.zeros(self.K, dtype=np.float64)
            active_mask = np.zeros(self.K, dtype=bool)

            zero_phi = {k: torch.zeros_like(v) for k, v in global_model.backbone.state_dict().items()}
            s_raw_vec = np.zeros(self.K, dtype=np.float64)

            for i in range(self.K):
                d_phi_i, d_heads_i = client_deltas[i]
                if compute_head_delta_norm(d_heads_i[c]) <= self.eps_upd:
                    # UD-1: Inactive RSU on head c is not penalized as malicious
                    s_hat[i] = 0.0
                    continue
                active_mask[i] = True
                if self.trust_mode in ("confidence_calibrated", "soft_dual_gate"):
                    cand_i = apply_delta(global_model, zero_phi, d_heads_i)
                    x_neg = d_ref[0][0] if (0 in d_ref) else None
                    zp, zn, rp, rn = compute_calibrated_ovr_score(
                        global_model, cand_i, x_c, x_neg, c, self.K, self.delta
                    )
                    tau_conf = self.t_cfg.get("tau_conf", 0.5)
                    neg_tol = self.t_cfg.get("neg_tol", 0.05)
                    if self.trust_mode == "soft_dual_gate":
                        # Balanced OvR improvement with explicit negative-evidence floor
                        bal = 0.5 * (zp + zn)
                        if (bal > tau_conf * rp) and (zn >= -neg_tol):
                            s_ic = bal - tau_conf * rp
                        else:
                            s_ic = min(bal - tau_conf * rp, zn)
                    else:
                        if (zp > tau_conf * rp) and (zn >= -tau_conf * rn):
                            s_ic = min(zp, 0.5 * (zp + zn)) - tau_conf * rp
                        else:
                            s_ic = min(zp - tau_conf * rp, zn)
                    s_raw_vec[i] = s_ic
                    s_hat[i] = s_ic
                elif self.trust_mode in ("candidate_a", "candidate_a_ovr", "candidate_c"):
                    # Decoupled head-only evaluation eliminates non-IID backbone drift
                    cand_i = apply_delta(global_model, zero_phi, d_heads_i)
                    x_neg = d_ref[0][0] if (self.trust_mode == "candidate_a_ovr" and 0 in d_ref) else None
                    s_ic = compute_bounded_loss_gain(global_model, cand_i, x_c, c, x_neg=x_neg)
                    s_raw_vec[i] = s_ic
                    s_hat[i] = s_ic  # Reject <= 0; eta_c checked via statistical veto
                else:
                    cand_i = apply_delta(global_model, d_phi_i, d_heads_i)
                    r_cand = compute_per_class_recall(cand_i, x_c, c)
                    if retention_mode:
                        s_ic = r_cand - (r_curr - self.tau_ret)
                    else:
                        s_ic = r_cand - r_curr
                    s_raw_vec[i] = s_ic
                    s_hat[i] = s_ic - eta_c

            if self.trust_mode == "candidate_b":
                if len(self.s_history) >= 2:
                    prev_mean = np.mean([h[:, c - 1] for h in self.s_history[-2:]], axis=0)
                    s_hat = (s_hat + 2.0 * prev_mean) / 3.0

            raw_u = np.where(active_mask, np.maximum(0.0, s_hat), 0.0)
            if status == "VALID" and raw_u.sum() > 0.0:
                alpha[:, c - 1] = raw_u / raw_u.sum()
            elif status == "VALID" and self.trust_mode == "candidate_c" and active_mask.sum() > 0:
                # Candidate C fallback: uniform over non-harmful active clients (s >= -eta_c)
                non_harm = active_mask & (s_raw_vec >= -eta_c)
                if non_harm.sum() > 0:
                    alpha[non_harm, c - 1] = 1.0 / non_harm.sum()
            else:
                alpha[:, c - 1] = 0.0  # Freeze head c when evidence insufficient or all <= 0

            diagnostics[c] = {
                "n_c": n_c,
                "n_min_strict": n_min,
                "strict_n_min_satisfied": bool(n_c >= n_min),
                "eps_c": eps_c,
                "eta_c": eta_c,
                "r_curr": r_curr,
                "retention_mode": retention_mode,
                "status": status,
                "active_clients": int(active_mask.sum()),
                "s_hat": s_hat.tolist(),
            }

        s_mat = np.zeros((self.K, self.C), dtype=np.float64)
        for c in range(1, self.C + 1):
            s_mat[:, c - 1] = diagnostics[c]["s_hat"]
        self.s_history.append(s_mat)
        self.alpha_history.append(alpha.copy())
        return alpha, diagnostics

    def detect_trust_farming(self, round_t: int, diagnostics: Dict[int, Dict]) -> List[Dict]:
        """Telemetry detector for role-switching / trust-farming oscillations."""
        events = []
        if len(self.alpha_history) < 2:
            return events
        prev_alpha = self.alpha_history[-2]
        for c in range(1, self.C + 1):
            eta_c = diagnostics[c]["eta_c"]
            s_hat = diagnostics[c]["s_hat"]
            for i in range(self.K):
                if prev_alpha[i, c - 1] > 0.0 and s_hat[i] < -eta_c:
                    events.append({
                        "round": round_t,
                        "type": "TRUST_FARMING_OSCILLATION",
                        "client": i,
                        "class": c,
                        "prev_alpha": float(prev_alpha[i, c - 1]),
                        "curr_s_hat": float(s_hat[i]),
                    })
        return events

    def anchored_checkpoint_rollback(
        self,
        cand_model: OvRV2XModel,
        d_ref: Dict[int, Tuple[np.ndarray, np.ndarray]],
        diagnostics: Dict[int, Dict],
    ) -> Tuple[OvRV2XModel, bool, float, float]:
        """Validate candidate model against anchored theta_best (Proposition 3-Revised)."""
        valid_classes = [c for c in range(1, self.C + 1) if diagnostics[c]["status"] == "VALID" and len(d_ref[c][0]) > 0]
        if not valid_classes:
            return cand_model, False, 0.0, 0.0

        r_min_cand = min(compute_per_class_recall(cand_model, d_ref[c][0], c) for c in valid_classes)
        r_min_best = min(compute_per_class_recall(self.theta_best, d_ref[c][0], c) for c in valid_classes)

        if r_min_cand < r_min_best - self.zeta:
            return self.theta_best, True, r_min_cand, r_min_best

        if r_min_cand > r_min_best:
            self.theta_best = apply_delta(
                cand_model,
                {k: torch.zeros_like(v) for k, v in cand_model.backbone.state_dict().items()},
                {c: {k: torch.zeros_like(v) for k, v in cand_model.heads[c - 1].state_dict().items()} for c in range(1, self.C + 1)},
            )
        return cand_model, False, r_min_cand, r_min_best

