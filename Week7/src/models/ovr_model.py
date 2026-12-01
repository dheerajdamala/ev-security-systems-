"""Shared backbone (phi) + C decoupled one-vs-rest heads ({h_c}) model."""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class OvRV2XModel(nn.Module):
    """Model theta = (phi, {h_c}_{c=1}^C) for V2X misbehavior detection."""

    def __init__(self, input_dim: int, num_classes: int, hidden_dim: int = 32):
        super().__init__()
        self.num_classes = num_classes  # misbehavior classes 1..C
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(num_classes)])

    def forward_logits(self, x: torch.Tensor) -> torch.Tensor:
        """Return (B, C) one-vs-rest logits for classes 1..C."""
        feat = self.backbone(x)
        logits = torch.cat([head(feat) for head in self.heads], dim=1)
        return logits

    def predict_classes(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Predict class 0 (normal) if all OvR probs < threshold, else argmax + 1."""
        probs = torch.sigmoid(self.forward_logits(x))
        max_probs, max_idx = torch.max(probs, dim=1)
        preds = torch.where(max_probs >= threshold, max_idx + 1, torch.zeros_like(max_idx))
        return preds

    def predict_ovr_binary(self, x: torch.Tensor, class_c: int, threshold: float = 0.5) -> torch.Tensor:
        """Predict binary {0, 1} for one-vs-rest head c (1-indexed)."""
        feat = self.backbone(x)
        prob = torch.sigmoid(self.heads[class_c - 1](feat).squeeze(-1))
        return (prob >= threshold).long()


def compute_ovr_loss(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute class-balanced binary cross-entropy loss across C one-vs-rest heads."""
    num_classes = logits.shape[1]
    loss = torch.tensor(0.0, device=logits.device)
    for c in range(1, num_classes + 1):
        target_c = (y == c).float()
        n_pos = float(target_c.sum().item())
        n_neg = float(len(target_c) - n_pos)
        pw = min(10.0, n_neg / max(1.0, n_pos)) if n_pos > 0 else 1.0
        bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=logits.device))
        loss = loss + bce(logits[:, c - 1], target_c)
    return loss / num_classes


def get_decomposed_state(model: OvRV2XModel) -> Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]]]:
    """Return (backbone_state, {c: head_c_state})."""
    phi = {k: v.detach().clone() for k, v in model.backbone.state_dict().items()}
    heads = {
        c: {k: v.detach().clone() for k, v in model.heads[c - 1].state_dict().items()}
        for c in range(1, model.num_classes + 1)
    }
    return phi, heads


def compute_delta(
    new_model: OvRV2XModel,
    base_model: OvRV2XModel,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]]]:
    """Compute Delta_i = (Delta_phi, {Delta_c})."""
    phi_new, heads_new = get_decomposed_state(new_model)
    phi_base, heads_base = get_decomposed_state(base_model)

    d_phi = {k: phi_new[k] - phi_base[k] for k in phi_base}
    d_heads = {
        c: {k: heads_new[c][k] - heads_base[c][k] for k in heads_base[c]}
        for c in heads_base
    }
    return d_phi, d_heads


def apply_delta(
    base_model: OvRV2XModel,
    d_phi: Dict[str, torch.Tensor],
    d_heads: Dict[int, Dict[str, torch.Tensor]],
) -> OvRV2XModel:
    """Return a new model with base_model + (d_phi, d_heads)."""
    cand = OvRV2XModel(
        input_dim=base_model.backbone[0].in_features,
        num_classes=base_model.num_classes,
        hidden_dim=base_model.backbone[0].out_features,
    )
    phi_base, heads_base = get_decomposed_state(base_model)
    cand.backbone.load_state_dict({k: phi_base[k] + d_phi[k] for k in phi_base})
    for c in range(1, base_model.num_classes + 1):
        cand.heads[c - 1].load_state_dict({k: heads_base[c][k] + d_heads[c][k] for k in heads_base[c]})
    return cand

