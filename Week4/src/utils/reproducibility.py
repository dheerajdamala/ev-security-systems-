"""Deterministic seeding, config validation, and structured logging."""

import json
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_and_validate_config(config_path: str) -> Dict[str, Any]:
    """Load YAML config and validate required sections and invariants."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    required_sections = ["experiment", "data", "physical_evidence", "trust", "attack"]
    for sec in required_sections:
        if sec not in cfg:
            raise ValueError(f"Missing required config section: {sec}")

    d = cfg["data"]
    ratio_sum = d["train_ratio"] + d["dref_ratio"] + d["test_ratio"]
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(f"Data split ratios must sum to 1.0, got {ratio_sum}")

    if not (0.0 <= cfg["attack"]["malicious_fraction"] < 0.5):
        raise ValueError("malicious_fraction must be in [0.0, 0.5)")

    if cfg["trust"]["delta"] <= 0.0 or cfg["trust"]["delta"] >= 1.0:
        raise ValueError("trust.delta must be in (0, 1)")

    return cfg


class RunLogger:
    """Writes round-level metrics and security events to JSONL files."""

    def __init__(self, log_dir: str, cfg: Dict[str, Any]):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        with open(self.log_dir / "config_snapshot.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        self.metrics_path = self.log_dir / "metrics.jsonl"
        self.events_path = self.log_dir / "security_events.jsonl"

    def log_round(self, record: Dict[str, Any]) -> None:
        with open(self.metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def log_event(self, event: Dict[str, Any]) -> None:
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")

