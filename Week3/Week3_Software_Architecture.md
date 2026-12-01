# Week 3 — Modular Python/PyTorch Software Architecture

**Root Directory:** `E:\final\Week3\` (implementation skeleton for Week 4)

---

## 1. Directory Structure & Module Responsibilities

```text
E:\final\Week3\
├── config/                  # YAML experiment, dataset, defense, and attack configs (seed-locked)
├── data/                    # VeReMi-Extension & secondary (CICIDS-2017/NSL-KDD) loaders, ID-disjoint splits
├── models/                  # Shared backbone (phi) + C decoupled one-vs-rest heads ({h_c})
├── federated/               # RSU client trainer, central server loop, head/backbone aggregation
├── trust/                   # Class-conditioned validation, factor-32 n_min gate, retention switch, anchored rollback
├── physical_evidence/       # Kinematic plausibility/temporal checks (CaTch), simulated RSU quorum, D_ref refresh
├── attacks/                 # Decoupled S1–S7 attack modules (L1/L2/L3, TF-reputation, TF-support, PoisonedFL)
├── baselines/               # FedAvg, FLTrust, FLShield, BaFFLe, GlobalRep, LFighter
├── evaluation/              # Per-class precision/recall, Macro-F1, worst-class recall, ASR, Wilcoxon/Holm-Bonferroni
├── tests/                   # Pytest unit, mathematical property, and adversarial edge-case test suites
├── experiments/             # Runner scripts executing YAML matrices across 5 seeds
├── logs/                    # Structured JSON/CSV metrics, security/rollback event logs, config snapshots
└── documentation/           # Week 1–3 memos, audits, and API specs
```

### Separation of Concerns
- **`attacks/` is strictly isolated from `trust/` and `federated/`:** Attacks only receive `(theta^t, local_data, [optional white-box/leak state])` and emit `Delta_i^t` (plus optional corrupted RSU evidence in S5/S6).
- **Reproducibility:** `experiments/run.py --config config/exp.yaml` sets `random`, `numpy`, `torch`, and `torch.backends.cudnn.deterministic = True` from `experiment.seed`, saving a frozen copy of the YAML config into `logs/<run_id>/`.

---

## 2. Module Dependency Diagram

```mermaid
flowchart LR
    Config["config/ (YAML + Seed)"] --> Experiments["experiments/"]
    Experiments --> Data["data/ (Disjoint Splits)"]
    Experiments --> Models["models/ (phi + {h_c})"]
    Experiments --> Federated["federated/ (Server & RSU Loop)"]
    Experiments --> Attacks["attacks/ (S1–S7)"]
    Experiments --> Baselines["baselines/"]
    Federated --> Physical["physical_evidence/ (Module A)"]
    Federated --> Trust["trust/ (Modules B, C, E)"]
    Physical --> Trust
    Federated --> Evaluation["evaluation/ (Metrics & Stats)"]
    Evaluation --> Logs["logs/"]
```

