"""Week 9 Phase 3: Hybrid Temporal Backbone + 20-Class Softmax Head + 19 OvR Trust Heads."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalBackbone(nn.Module):
    """Configurable temporal feature extractor (mlp | cnn | gru) mapping (B, W, F) -> (B, H)."""

    def __init__(self, in_dim: int, w_seq: int = 5, hidden_dim: int = 128, arch: str = "mlp"):
        super().__init__()
        self.in_dim = in_dim
        self.w_seq = w_seq
        self.hidden_dim = hidden_dim
        self.arch = arch.lower()

        if self.arch == "mlp":
            self.net = nn.Sequential(
                nn.Flatten(),
                nn.Linear(w_seq * in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
        elif self.arch == "cnn":
            self.conv = nn.Sequential(
                nn.Conv1d(in_dim, hidden_dim, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Flatten(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
        elif self.arch == "gru":
            self.gru = nn.GRU(in_dim, hidden_dim, batch_first=True)
            self.proj = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU())
        else:
            raise ValueError(f"Unsupported temporal backbone arch: {arch}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if self.arch == "mlp":
            return self.net(x)
        if self.arch == "cnn":
            return self.conv(x.transpose(1, 2))
        _, h_n = self.gru(x)
        return self.proj(h_n[-1])


class HybridTemporalV2XModel(nn.Module):
    """Hybrid architecture: shared temporal backbone + 20-class softmax head + 19 OvR trust heads."""

    def __init__(
        self,
        in_dim: int = 12,
        w_seq: int = 5,
        hidden_dim: int = 128,
        num_total_classes: int = 20,
        arch: str = "mlp",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.w_seq = w_seq
        self.hidden_dim = hidden_dim
        self.num_total_classes = num_total_classes
        self.num_attack_classes = num_total_classes - 1
        self.arch = arch

        self.backbone = TemporalBackbone(in_dim=in_dim, w_seq=w_seq, hidden_dim=hidden_dim, arch=arch)
        self.softmax_head = nn.Linear(hidden_dim, num_total_classes)
        self.ovr_heads = nn.ModuleList([nn.Linear(hidden_dim, 1) for _ in range(self.num_attack_classes)])

    def forward_all(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.backbone(x)
        sm_logits = self.softmax_head(z)
        sm_probs = F.softmax(sm_logits, dim=1)
        ovr_logits = torch.cat([h(z) for h in self.ovr_heads], dim=1)
        ovr_probs = torch.sigmoid(ovr_logits)
        conf, pred = torch.max(sm_probs, dim=1)
        return {
            "z": z,
            "softmax_logits": sm_logits,
            "softmax_probs": sm_probs,
            "ovr_logits": ovr_logits,
            "ovr_probs": ovr_probs,
            "pred_class": pred,
            "confidence": conf,
        }

    def predict_classes(self, x: torch.Tensor, mode: str = "softmax", threshold: float = 0.5) -> torch.Tensor:
        out = self.forward_all(x)
        if mode == "ovr":
            mp, mi = torch.max(out["ovr_probs"], dim=1)
            return torch.where(mp >= threshold, mi + 1, torch.zeros_like(mi))
        return out["pred_class"]


def compute_hybrid_loss(
    out: Dict[str, torch.Tensor],
    y: torch.Tensor,
    lam_ovr: float = 0.5,
    ce_weights: Optional[torch.Tensor] = None,
    ovr_pw_cap: float = 5.0,
    use_softmax: bool = True,
    detach_ovr_backbone: bool = False,
    model: Optional[HybridTemporalV2XModel] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute L = L_softmax + lambda * L_ovr with optional class-weighted CE and detached OvR."""
    l_sm = torch.tensor(0.0, device=y.device)
    if use_softmax:
        l_sm = F.cross_entropy(out["softmax_logits"], y, weight=ce_weights)

    l_ovr = torch.tensor(0.0, device=y.device)
    if lam_ovr > 0.0:
        if detach_ovr_backbone and model is not None:
            z_det = out["z"].detach()
            ovr_logits = torch.cat([h(z_det) for h in model.ovr_heads], dim=1)
        else:
            ovr_logits = out["ovr_logits"]

        num_att = ovr_logits.shape[1]
        for c in range(1, num_att + 1):
            tc = (y == c).float()
            npos = float(tc.sum().item())
            nneg = float(len(tc) - npos)
            pw = min(ovr_pw_cap, nneg / max(1.0, npos)) if npos > 0 else 1.0
            l_ovr = l_ovr + F.binary_cross_entropy_with_logits(
                ovr_logits[:, c - 1], tc, pos_weight=torch.tensor([pw], device=y.device)
            )
        l_ovr = l_ovr / float(num_att)

    total = l_sm + lam_ovr * l_ovr
    return total, l_sm, l_ovr


def clone_hybrid_model(model: HybridTemporalV2XModel) -> HybridTemporalV2XModel:
    copy_m = HybridTemporalV2XModel(
        in_dim=model.in_dim,
        w_seq=model.w_seq,
        hidden_dim=model.hidden_dim,
        num_total_classes=model.num_total_classes,
        arch=model.arch,
    )
    copy_m.load_state_dict({k: v.clone() for k, v in model.state_dict().items()})
    return copy_m


def extract_hybrid_delta(
    base: HybridTemporalV2XModel, local: HybridTemporalV2XModel
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]]]:
    d_bb = {k: local.backbone.state_dict()[k] - base.backbone.state_dict()[k] for k in base.backbone.state_dict()}
    d_sm = {k: local.softmax_head.state_dict()[k] - base.softmax_head.state_dict()[k] for k in base.softmax_head.state_dict()}
    d_ovr = {
        c: {k: local.ovr_heads[c - 1].state_dict()[k] - base.ovr_heads[c - 1].state_dict()[k] for k in base.ovr_heads[c - 1].state_dict()}
        for c in range(1, base.num_attack_classes + 1)
    }
    return d_bb, d_sm, d_ovr


def apply_hybrid_delta(
    base: HybridTemporalV2XModel,
    d_bb: Dict[str, torch.Tensor],
    d_sm: Dict[str, torch.Tensor],
    d_ovr: Dict[int, Dict[str, torch.Tensor]],
) -> HybridTemporalV2XModel:
    updated = clone_hybrid_model(base)
    bb_st = updated.backbone.state_dict()
    for k in bb_st:
        bb_st[k] = bb_st[k] + d_bb[k]
    updated.backbone.load_state_dict(bb_st)

    sm_st = updated.softmax_head.state_dict()
    for k in sm_st:
        sm_st[k] = sm_st[k] + d_sm[k]
    updated.softmax_head.load_state_dict(sm_st)

    for c in range(1, updated.num_attack_classes + 1):
        hst = updated.ovr_heads[c - 1].state_dict()
        for k in hst:
            hst[k] = hst[k] + d_ovr[c][k]
        updated.ovr_heads[c - 1].load_state_dict(hst)
    return updated

