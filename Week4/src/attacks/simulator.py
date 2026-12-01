"""Phase 6: Deterministic Attack Simulator for Scenarios S1–S7 (decoupled from trust/federated)."""

from typing import Dict, List, Tuple

import numpy as np
import torch


class AttackSimulator:
    """Applies configured poisoning scenarios S1–S7 to malicious RSU deltas."""

    def __init__(self, cfg: Dict):
        self.a_cfg = cfg["attack"]
        self.K = cfg["experiment"]["num_clients"]
        self.C = cfg["experiment"]["num_classes"]
        self.scenario = self.a_cfg["scenario"]
        self.activation_round = self.a_cfg["activation_round"]
        self.target_classes = [c for c in self.a_cfg["target_classes"] if 1 <= c <= self.C]
        if not self.target_classes:
            self.target_classes = [1]

        self.rng = np.random.default_rng(cfg["experiment"]["seed"] + 500)
        num_mal = max(1, int(round(self.K * self.a_cfg["malicious_fraction"]))) if self.scenario != "NONE" else 0
        if self.scenario == "S1_SINGLE":
            num_mal = 1
        self.malicious_ids: List[int] = sorted(self.rng.choice(self.K, size=num_mal, replace=False).tolist()) if num_mal > 0 else []

        # PoisonedFL fixed random sign direction across rounds (S7)
        self.poisonedfl_signs: Dict[str, torch.Tensor] = {}

    def get_role_split(self, round_t: int) -> Tuple[List[int], List[int]]:
        """Return (builders, spenders) for TF-reputation (S3/S6)."""
        if not self.malicious_ids:
            return [], []
        if self.scenario not in ("S3_TF_REPUTATION", "S6_COMBINED"):
            return [], self.malicious_ids
        if round_t < self.activation_round:
            return self.malicious_ids, []

        M = max(2, int(self.a_cfg["trust_farming"]["num_groups_M"]))
        m = max(1, int(self.a_cfg["trust_farming"]["rotation_period_m"]))
        active_group = ((round_t - self.activation_round) // m) % M
        builders, spenders = [], []
        for idx, cid in enumerate(self.malicious_ids):
            if (idx % M) == active_group:
                spenders.append(cid)
            else:
                builders.append(cid)
        return builders, spenders

    def apply_attacks(
        self,
        round_t: int,
        client_deltas: List[Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]]]],
    ) -> List[Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]]]]:
        """Modify deltas of active malicious/spender RSUs according to S1–S7."""
        if self.scenario == "NONE" or not self.malicious_ids:
            return client_deltas

        builders, spenders = self.get_role_split(round_t)
        scale = float(self.a_cfg.get("poison_scale", 1.0))
        out = list(client_deltas)

        if round_t < self.activation_round and self.scenario not in ("S3_TF_REPUTATION", "S6_COMBINED"):
            return out

        for idx, cid in enumerate(spenders):
            d_phi, d_heads = out[cid]
            new_phi = {k: v.clone() for k, v in d_phi.items()}
            new_heads = {c: {k: v.clone() for k, v in d_heads[c].items()} for c in d_heads}

            if self.scenario in ("S1_SINGLE", "S3_TF_REPUTATION", "S6_COMBINED"):
                # Invert target head updates while leaving non-target heads honest
                for c in self.target_classes:
                    for k in new_heads[c]:
                        new_heads[c][k] = -scale * new_heads[c][k]

            elif self.scenario == "S2_BLINDING":
                # Partition spenders across S: each harms only 1 class in S
                target_c = self.target_classes[idx % len(self.target_classes)]
                for k in new_heads[target_c]:
                    new_heads[target_c][k] = -scale * new_heads[target_c][k]

            elif self.scenario == "S4_TF_SUPPORT":
                # Subtle stealthy perturbation within confidence band
                stealth = float(self.a_cfg["tf_support"]["max_stealth_shift"])
                for c in self.target_classes:
                    for k in new_heads[c]:
                        new_heads[c][k] = -stealth * new_heads[c][k]

            elif self.scenario == "S7_POISONEDFL":
                # Multi-round sign consistency across rounds
                for c in new_heads:
                    for k in new_heads[c]:
                        key = f"h_{c}_{k}"
                        if key not in self.poisonedfl_signs:
                            self.poisonedfl_signs[key] = torch.sign(torch.randn_like(new_heads[c][k]))
                        mag = torch.norm(new_heads[c][k]) + 1e-6
                        new_heads[c][k] = scale * mag * self.poisonedfl_signs[key]

            out[cid] = (new_phi, new_heads)
        return out

