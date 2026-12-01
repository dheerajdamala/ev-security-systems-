"""Phase 7 & 8: 5-Seed Confirmatory Experiments, Security Regression & Statistical Validation."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon

from experiments.run_fl import run_experiment


os.environ["LOKY_MAX_CPU_COUNT"] = "4"
CFG_PATH = r"E:\final\Week6\configs\week5_main.yaml"
OUT_ROOT = Path(r"E:\final\Week6\outputs\logs\confirmatory")
METRICS_DIR = Path(r"E:\final\Week6\outputs\metrics")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
SCENARIOS = ["NONE", "S2_BLINDING", "S3_TF_REPUTATION", "S6_COMBINED"]
METHODS = [
    ("original", {"aggregator": "class_conditioned", "trust_mode": "original", "backbone_agg": "uniform_clipped"}),
    ("candidate_a_ovr", {"aggregator": "class_conditioned", "trust_mode": "candidate_a_ovr", "backbone_agg": "coord_median"}),
    ("fltrust_corr", {"aggregator": "fltrust"}),
    ("global_rep", {"aggregator": "global_rep"}),
    ("lfighter", {"aggregator": "lfighter"}),
    ("fedavg", {"aggregator": "fedavg"}),
]


def _holm_bonferroni(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def main():
    rows = []
    for sc in SCENARIOS:
        for name, t_ov in METHODS:
            for seed in SEEDS:
                log_dir = OUT_ROOT / f"{sc}_{name}_s{seed}"
                ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
                res = run_experiment(
                    CFG_PATH,
                    str(log_dir),
                    overrides={
                        "experiment": {"seed": seed, "num_rounds": 8},
                        "trust": t_ov,
                        "attack": {"scenario": sc, "ref_malicious_fraction": ref_mal},
                    },
                )
                last = json.loads((log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
                rows.append({
                    "scenario": sc,
                    "method": name,
                    "seed": seed,
                    "overall_acc": res["overall_acc"],
                    "macro_f1": res["macro_f1"],
                    "worst_class_recall": res["worst_class_recall"],
                    "honest_acceptance_rate": last["honest_acceptance_rate"],
                    "malicious_acceptance_rate": last["malicious_acceptance_rate"],
                    "target_head_malicious_weight": last["target_head_malicious_weight"],
                    "trust_estimation_error": last["trust_estimation_error"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "confirmatory_5seed_raw.csv", index=False)

    # Summary with 95% CI (t-interval, df=4)
    t_crit = float(student_t.ppf(0.975, df=len(SEEDS) - 1))
    summary = []
    for (sc, name), g in df.groupby(["scenario", "method"]):
        n = len(g)
        acc_m, acc_s = g["overall_acc"].mean(), g["overall_acc"].std(ddof=1)
        f1_m, f1_s = g["macro_f1"].mean(), g["macro_f1"].std(ddof=1)
        wr_m, wr_s = g["worst_class_recall"].mean(), g["worst_class_recall"].std(ddof=1)
        summary.append({
            "scenario": sc,
            "method": name,
            "acc_mean": acc_m,
            "acc_ci95": t_crit * acc_s / np.sqrt(n),
            "f1_mean": f1_m,
            "wr_mean": wr_m,
            "wr_std": wr_s,
            "hon_acc": g["honest_acceptance_rate"].mean(),
            "mal_acc": g["malicious_acceptance_rate"].mean(),
            "tgt_mal_w": g["target_head_malicious_weight"].mean(),
        })
    sum_df = pd.DataFrame(summary)
    sum_df.to_csv(METRICS_DIR / "confirmatory_5seed_summary.csv", index=False)
    print("=== 5-SEED SUMMARY ===")
    print(sum_df.round(4).to_string(index=False))

    # Paired Wilcoxon tests: candidate_a_ovr vs baselines on worst_class_recall & overall_acc
    stat_rows = []
    for sc in SCENARIOS:
        a = df[(df["scenario"] == sc) & (df["method"] == "candidate_a_ovr")].sort_values("seed")
        pvals_acc, pvals_wr, comps = [], [], []
        for other in ["original", "fltrust_corr", "global_rep", "lfighter", "fedavg"]:
            b = df[(df["scenario"] == sc) & (df["method"] == other)].sort_values("seed")
            diff_acc = a["overall_acc"].to_numpy() - b["overall_acc"].to_numpy()
            diff_wr = a["worst_class_recall"].to_numpy() - b["worst_class_recall"].to_numpy()
            p_acc = 1.0 if np.allclose(diff_acc, 0) else float(wilcoxon(diff_acc).pvalue)
            p_wr = 1.0 if np.allclose(diff_wr, 0) else float(wilcoxon(diff_wr).pvalue)
            d_acc = float(diff_acc.mean() / (diff_acc.std(ddof=1) + 1e-12))
            pvals_acc.append(p_acc)
            pvals_wr.append(p_wr)
            comps.append((other, diff_acc.mean(), diff_wr.mean(), d_acc, p_acc, p_wr))
        adj_acc = _holm_bonferroni(pvals_acc)
        adj_wr = _holm_bonferroni(pvals_wr)
        for idx, (other, da, dw, d_eff, pa, pw) in enumerate(comps):
            stat_rows.append({
                "scenario": sc, "vs_method": other,
                "diff_acc": round(da, 4), "cohens_d_acc": round(d_eff, 3), "p_acc": round(pa, 4), "p_acc_holm": round(float(adj_acc[idx]), 4),
                "diff_wr": round(dw, 4), "p_wr": round(pw, 4), "p_wr_holm": round(float(adj_wr[idx]), 4),
            })
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(METRICS_DIR / "statistical_tests.csv", index=False)
    print("\n=== PAIRED WILCOXON + HOLM-BONFERRONI ===")
    print(stat_df.to_string(index=False))


if __name__ == "__main__":
    main()

