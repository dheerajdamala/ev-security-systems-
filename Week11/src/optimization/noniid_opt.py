"""Week 10 Phase 3: Non-IID Optimization (FedProx & SCAFFOLD Control Variates)."""

from typing import Dict, List, Optional
import torch


def fedprox_penalty(model: torch.nn.Module, global_params: Dict[str, torch.Tensor], mu: float) -> torch.Tensor:
    """Exact FedProx proximal term (mu / 2) * ||theta - theta_t||_2^2."""
    if mu <= 0.0:
        return torch.tensor(0.0)
    reg = torch.tensor(0.0)
    for name, param in model.named_parameters():
        if param.requires_grad and name in global_params:
            diff = param - global_params[name]
            reg = reg + torch.sum(diff * diff)
    return 0.5 * mu * reg


class ScaffoldState:
    """Maintains exact server (c) and per-client (c_i) SCAFFOLD control variates."""

    def __init__(self, model: torch.nn.Module, num_clients: int):
        self.num_clients = num_clients
        self.c_server: Dict[str, torch.Tensor] = {
            k: torch.zeros_like(v.data) for k, v in model.named_parameters() if v.requires_grad
        }
        self.c_clients: List[Dict[str, torch.Tensor]] = [
            {k: torch.zeros_like(v.data) for k, v in model.named_parameters() if v.requires_grad}
            for _ in range(num_clients)
        ]

    def apply_gradient_correction(self, model: torch.nn.Module, client_id: int) -> None:
        """Apply g <- g - c_i + c_server before optimizer.step()."""
        ci = self.c_clients[client_id]
        for name, param in model.named_parameters():
            if param.grad is not None and name in self.c_server:
                param.grad.data.add_(self.c_server[name] - ci[name])

    def update_client_variate(
        self,
        client_id: int,
        global_params: Dict[str, torch.Tensor],
        local_params: Dict[str, torch.Tensor],
        num_steps: int,
        lr: float,
    ) -> Dict[str, torch.Tensor]:
        """Option II: c_i^+ = c_i - c + (1 / (K * eta)) * (theta_t - theta_i)."""
        denom = max(1e-9, float(max(1, num_steps)) * lr)
        delta_c: Dict[str, torch.Tensor] = {}
        new_ci: Dict[str, torch.Tensor] = {}
        for name in self.c_server:
            ci_old = self.c_clients[client_id][name]
            c_old = self.c_server[name]
            ci_new = ci_old - c_old + (global_params[name] - local_params[name]) / denom
            delta_c[name] = ci_new - ci_old
            new_ci[name] = ci_new
        self.c_clients[client_id] = new_ci
        return delta_c

    def update_server_variate(self, delta_cs: List[Dict[str, torch.Tensor]]) -> None:
        """c^+ = c + (1 / N) * sum_i (c_i^+ - c_i)."""
        if not delta_cs:
            return
        scale = 1.0 / float(self.num_clients)
        for name in self.c_server:
            agg_dc = sum(dc[name] for dc in delta_cs)
            self.c_server[name] = self.c_server[name] + scale * agg_dc
