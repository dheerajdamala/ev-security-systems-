# Week 6 — Statistical Validation Report (5 Seeds)

**Seeds:** `[42, 43, 44, 45, 46]` ($n = 5$)  
**Raw & Statistical Outputs:** `E:\final\Week6\outputs\metrics\confirmatory_5seed_raw.csv`, `statistical_tests.csv`.

---

## 1. Key 5-Seed Comparisons (`candidate_a_ovr` vs. Baselines)

| Scenario | Comparison | $\Delta$ Overall Acc | Cohen's $d$ (Acc) | Wilcoxon $p_{\text{acc}}$ | Holm-Adj $p_{\text{acc}}$ | $\Delta$ Worst-Class Recall | Holm-Adj $p_{\text{wr}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NONE** | vs `original` | `+0.1863` | `+0.734` | `0.1875` | `0.6250` | `-0.0776` | `1.0000` |
| **NONE** | vs `fedavg` | `-0.1565` | `-0.864` | `0.1250` | `0.6250` | `-0.1480` | `1.0000` |
| **S2_BLINDING** | vs `original` | **`+0.4689`** | **`+2.824`** | `0.0625` | `0.3125` | **`+0.2404`** | `0.3125` |
| **S2_BLINDING** | vs `lfighter` | `-0.1143` | `-0.786` | `0.1250` | `0.3750` | `+0.1263` | `1.0000` |
| **S3_TF_REPUTATION** | vs `original` | `+0.3134` | `+1.388` | `0.1250` | `0.3750` | `+0.1061` | `1.0000` |
| **S3_TF_REPUTATION** | vs `global_rep` | `-0.1396` | `-0.927` | `0.1250` | `0.3750` | `-0.0323` | `1.0000` |

## 2. Statistical Power Limitation (Honest Disclosure)
For $n = 5$ paired observations, the minimum achievable two-sided Wilcoxon signed-rank $p$-value is $2 \times (0.5)^5 = \mathbf{0.0625} > 0.05$. Therefore, **no comparison achieves statistical significance at $\alpha = 0.05$ after Holm-Bonferroni correction** (`p_holm >= 0.3125`), despite large observed effect sizes (e.g., Cohen's $d = 2.824$ on `S2_BLINDING` vs `original`). **Week 7 confirmatory runs must use $n \ge 10$ seeds** to achieve statistical power for $\alpha = 0.05$.

