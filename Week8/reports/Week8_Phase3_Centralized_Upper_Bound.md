# Week 8 — Phase 3: Centralized Learning Upper Bound

**Source:** `E:\final\Week8\outputs\diagnostics\phase3_centralized_upper_bound.csv`  
**Setup:** Identical `real_veremi_15k.csv.gz` sender-disjoint Train / $D_{\text{ref}}$ (val) / Test splits, early stopping on validation loss only, `25` epochs.

| Model | Overall Acc | Macro-F1 | Weighted-F1 | Worst-Class Recall | Class-0 Recall | Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `MLP_32_ovr_balanced` (Week 7 arch) | `0.1547` | `0.1168` | `0.1321` | `0.0000` | `0.1173` | `28.73` |
| `MLP_128_ovr_balanced` | `0.2263` | `0.1609` | `0.2280` | `0.0000` | `0.2836` | `26.34` |
| `MLP_32_ce_standard` | `0.3177` | `0.1344` | `0.2730` | `0.0000` | `0.6300` | `6.01` |
| `MLP_128_ce_weighted` | `0.2703` | `0.1734` | `0.2717` | `0.0000` | `0.4018` | `8.79` |
| `MLP_256_ce_weighted` | `0.2847` | `0.1864` | `0.2842` | `0.0000` | `0.4364` | `10.37` |
| `HistGradientBoosting` | **`0.5217`** | **`0.3409`** | **`0.5147`** | `0.0000` | **`0.8527`** | `36.34` |

## Key Answers
1. **Can centralized training learn the 20-class task?** Partially (`HistGradientBoosting` reaches `0.5217` acc / `0.3409` Macro-F1), whereas single-frame z-score MLPs top out at `0.1864` Macro-F1 (`MLP_256_ce_weighted`) because `dt/e_pv/e_va` outliers compress normal values and single frames miss temporal replay/DoS/constant-position patterns.
2. **Does the 32-unit MLP underfit?** Yes (`0.1168` vs `0.1609` Macro-F1 for `128` units), compounded by raw z-score outlier compression.

