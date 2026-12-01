# Week 8 — Phase 5: Model Capacity, Preprocessing, Loss & Temporal Recovery

**Source:** `E:\final\Week8\outputs\diagnostics\phase5_model_recovery.csv` (controlled single-factor centralized ablations on `real_veremi_15k.csv.gz`).

| Experiment | Configuration | Overall Acc | Macro-F1 | Worst-Class Recall | Nonzero Attack Classes (out of 19) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **A (Capacity, raw)** | `hidden=32` | `0.1507` | `0.1368` | `0.0000` | `15` |
| **A (Capacity, raw)** | `hidden=64` | `0.2220` | `0.1602` | `0.0000` | `17` |
| **A (Capacity, raw)** | `hidden=128` | `0.2497` | `0.1815` | `0.0100` | `19` |
| **A (Capacity, raw)** | `hidden=256` | `0.2527` | `0.1806` | `0.0000` | `18` |
| **B (`log1p+clip`, `h=128`)** | `pw_cap=1.0` | `0.4220` | `0.1962` | `0.0000` | `12` |
| **B (`log1p+clip`, `h=128`)** | `pw_cap=3.0` | **`0.4317`** | `0.2062` | `0.0000` | `12` |
| **B (`log1p+clip`, `h=128`)** | `pw_cap=5.0` | `0.3603` | `0.2116` | `0.0000` | `14` |
| **B (`log1p+clip`, `h=128`)** | `pw_cap=10.0` | `0.2930` | `0.2122` | `0.0000` | `15` |
| **D (Temporal $W=5$, `log1p+clip`)** | `TemporalMLP_128` | `0.3857` | **`0.3233`** | **`0.0323`** | **`19`** |
| **D (Temporal $W=5$, `log1p+clip`)** | `Temporal1DCNN_64` | **`0.4070`** | `0.2958` | **`0.0316`** | **`19`** |

## Key Findings
1. **Outlier-Safe `log1p + clip` (`e_pv <= 500`, `e_va <= 200`, `dt <= 20`):** Immediately boosts single-frame `h=128` accuracy from `0.2497` to **`0.4317`** (`pw=3.0`).
2. **Temporal Multi-Frame Windows ($W=5$ consecutive BSMs, sender-disjoint):** Boosts `Macro-F1` from `0.1368` (`hidden=32`) to **`0.3233`** (`TemporalMLP_128`) and makes **worst-class recall strictly nonzero (`0.0323`) across all 19/19 attack classes!**

