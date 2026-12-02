"""Week 10 Phase 5: Sender-Level Effective Support & Minority-Class-Aware Aggregation."""

from typing import Dict, Tuple
import numpy as np
import torch


def compute_effective_sender_support(
    senders: np.ndarray,
    labels: np.ndarray,
    num_classes: int = 20,
    m_cap: int = 10,
) -> Tuple[float, np.ndarray]:
    """Compute sender-capped effective sample size N_eff overall and per class."""
    n_eff_class = np.zeros(num_classes, dtype=np.float64)
    u_senders = np.unique(senders)
    n_eff_total = 0.0
    for s in u_senders:
        mask_s = senders == s
        n_eff_total += float(min(int(mask_s.sum()), m_cap))
        ys = labels[mask_s]
        for c in np.unique(ys):
            n_eff_class[int(c)] += float(min(int((ys == c).sum()), m_cap))
    return n_eff_total, n_eff_class


def compute_class_balanced_ce_weights(
    labels: np.ndarray,
    num_classes: int = 20,
    beta: float = 0.999,
    min_w: float = 0.5,
    max_w: float = 3.0,
) -> torch.Tensor:
    """Cui et al. (2019) effective-number class-balanced weights, safely bounded."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    eff_num = 1.0 - np.power(beta, np.maximum(1.0, counts))
    raw_w = (1.0 - beta) / np.maximum(1e-9, eff_num)
    raw_w = np.where(counts > 0, raw_w, 0.0)
    if raw_w.mean() > 0:
        raw_w = raw_w / raw_w.mean()
    bounded = np.clip(raw_w, min_w, max_w).astype(np.float32)
    return torch.tensor(bounded, dtype=torch.float32)


def combine_trust_and_sender_support(
    alpha: np.ndarray,
    client_class_neff: np.ndarray,
    use_sender_support: bool = True,
) -> np.ndarray:
    """Combine per-class trust alpha[K, C_att] with sender-capped class support N_eff(i, c)."""
    if not use_sender_support:
        return alpha.copy()
    k_clients, c_att = alpha.shape
    out = np.zeros_like(alpha)
    for c_idx in range(c_att):
        cls_id = c_idx + 1
        a_c = alpha[:, c_idx]
        if a_c.sum() <= 0.0:
            continue
        sup = np.sqrt(np.maximum(1.0, client_class_neff[:, cls_id]))
        comb = a_c * sup
        if comb.sum() > 0.0:
            out[:, c_idx] = comb / comb.sum()
        else:
            out[:, c_idx] = a_c / a_c.sum()
    return out
