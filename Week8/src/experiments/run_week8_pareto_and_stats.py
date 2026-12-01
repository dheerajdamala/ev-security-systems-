"""Phases 6, 7 & 8: Security-Utility Pareto, Statistical Validation, and Ablations on Real VeReMi-Extension."""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon

from experiments.run_fl import run_experiment


os.environ["LOKY_MAX_CPU_COUNT"] = "4"
SUB_CSV = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
CFG_PATH = r"E:\final\Week8\configs\week7_real_veremi.yaml"
OUT_ROOT = Path(r"E:\final\Week8\outputs\logs\pareto")
METRICS_DIR = Path(r"E:\final\Week8\outputs\metrics")
PLOTS_DIR = Path(r"E:\final\Week8\outputs\plots")
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def _holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = rmax
    return adj


def main():
    seeds_5 = [42, 43, 44, 45, 46]
    scenarios = ["NONE", "S2_BLINDING", "S3_TF_REPUTATION", "S6_COMBINED", "S7_POISONEDFL"]
    configs = [
        ("fedavg", {"aggregator": "fedavg"}, {}),
        ("fltrust_corr", {"aggregator": "fltrust"}, {}),
        ("candidate_a_ovr", {"aggregator": "class_conditioned", "trust_mode": "candidate_a_ovr", "backbone_agg": "coord_median"}, {}),
        ("dual_w7_t0.1", {"aggregator": "class_conditioned", "trust_mode": "confidence_calibrated", "backbone_agg": "coord_median", "tau_conf": 0.1}, {}),
        ("dual_t0.0", {"aggregator": "class_conditioned", "trust_mode": "confidence_calibrated", "backbone_agg": "coord_median", "tau_conf": 0.0}, {}),
        ("soft_dual_0.05", {"aggregator": "class_conditioned", "trust_mode": "soft_dual_gate", "backbone_agg": "coord_median", "tau_conf": 0.05, "neg_tol": 0.05}, {}),
        ("soft_dual_0.10", {"aggregator": "class_conditioned", "trust_mode": "soft_dual_gate", "backbone_agg": "coord_median", "tau_conf": 0.05, "neg_tol": 0.10}, {}),
    ]

    rows = []
    for sc in scenarios:
        for cname, tov, pov in configs:
            for seed in seeds_5:
                log_dir = OUT_ROOT / f"{sc}_{cname}_s{seed}"
                ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
                res = run_experiment(
                    CFG_PATH, str(log_dir),
                    overrides={
                        "experiment": {"seed": seed, "num_rounds": 8, "hidden_dim": 128, "batch_size": 256, "lr": 0.008},
                        "data": {"veremi_path": SUB_CSV, "log_clip_kinematics": True},
                        "trust": tov,
                        "physical_evidence": pov,
                        "attack": {"scenario": sc, "ref_malicious_fraction": ref_mal},
                    },
                )
                last = json.loads((log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
                rows.append({
                    "scenario": sc, "method": cname, "seed": seed,
                    "overall_acc": res["overall_acc"], "macro_f1": res["macro_f1"],
                    "weighted_f1": res["weighted_f1"], "worst_class_recall": res["worst_class_recall"],
                    "honest_acc": last["honest_acceptance_rate"],
                    "mal_acc": last["malicious_acceptance_rate"],
                    "tgt_mal_w": last["target_head_malicious_weight"],
                    "asr": last["attack_success_rate"],
                })

    # Phase 8: Additional Ablations on S2_BLINDING & S6_COMBINED (3 seeds)
    abl_configs = [
        ("ablate_no_eb_t0.0", "S2_BLINDING", {"aggregator": "class_conditioned", "trust_mode": "soft_dual_gate", "backbone_agg": "coord_median", "tau_conf": 0.0, "neg_tol": 0.05}, {}),
        ("ablate_no_neg_gate", "S2_BLINDING", {"aggregator": "class_conditioned", "trust_mode": "soft_dual_gate", "backbone_agg": "coord_median", "tau_conf": 0.05, "neg_tol": 1.0}, {}),
        ("ablate_quorum_q1", "S6_COMBINED", {"aggregator": "class_conditioned", "trust_mode": "soft_dual_gate", "backbone_agg": "coord_median", "tau_conf": 0.05, "neg_tol": 0.05}, {"quorum_q": 1}),
        ("ablate_refresh_W999", "S3_TF_REPUTATION", {"aggregator": "class_conditioned", "trust_mode": "soft_dual_gate", "backbone_agg": "coord_median", "tau_conf": 0.05, "neg_tol": 0.05}, {"refresh_period_W": 999}),
    ]
    abl_rows = []
    for aname, sc, tov, pov in abl_configs:
        for seed in [42, 43, 44]:
            log_dir = OUT_ROOT / f"abl_{aname}_s{seed}"
            ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
            res = run_experiment(
                CFG_PATH, str(log_dir),
                overrides={
                    "experiment": {"seed": seed, "num_rounds": 8, "hidden_dim": 128, "batch_size": 256, "lr": 0.008},
                    "data": {"veremi_path": SUB_CSV, "log_clip_kinematics": True},
                    "trust": tov, "physical_evidence": pov,
                    "attack": {"scenario": sc, "ref_malicious_fraction": ref_mal},
                },
            )
            last = json.loads((log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            abl_rows.append({
                "ablation": aname, "scenario": sc, "seed": seed,
                "acc": res["overall_acc"], "f1": res["macro_f1"],
                "worst_rec": res["worst_class_recall"],
                "hon": last["honest_acceptance_rate"], "tgt_mal": last["target_head_malicious_weight"],
            })
    pd.DataFrame(abl_rows).groupby(["ablation", "scenario"]).mean(numeric_only=True).drop(columns=["seed"]).reset_index().to_csv(
        METRICS_DIR / "week8_ablations.csv", index=False
    )

    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "week8_pareto_raw.csv", index=False)

    t_crit = float(student_t.ppf(0.975, df=len(seeds_5) - 1))
    sum_rows = []
    for (sc, m), g in df.groupby(["scenario", "method"]):
        sum_rows.append({
            "scenario": sc, "method": m,
            "acc_mean": g["overall_acc"].mean(), "acc_ci95": t_crit * g["overall_acc"].std(ddof=1) / np.sqrt(len(g)),
            "f1_mean": g["macro_f1"].mean(), "wr_mean": g["worst_class_recall"].mean(),
            "hon_acc": g["honest_acc"].mean(), "mal_acc": g["mal_acc"].mean(), "tgt_mal_w": g["tgt_mal_w"].mean(),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(METRICS_DIR / "week8_pareto_summary.csv", index=False)
    print("=== WEEK 8 PARETO SUMMARY (5 SEEDS) ===")
    print(sum_df.round(4).to_string(index=False))

    # Pareto Plot on S2_BLINDING & S3_TF_REPUTATION
    fig, ax = plt.subplots(figsize=(8, 6))
    for sc, marker in [("S2_BLINDING", "o"), ("S3_TF_REPUTATION", "s")]:
        sub = sum_df[sum_df["scenario"] == sc]
        for _, r in sub.iterrows():
            ax.scatter(r["tgt_mal_w"], r["acc_mean"], marker=marker, s=90)
            ax.annotate(f"{r['method']} ({sc[:2]})", (r["tgt_mal_w"] + 0.01, r["acc_mean"]), fontsize=7)
    ax.set_xlabel("Target-Head Malicious Weight Leakage (Lower = More Secure)")
    ax.set_ylabel("Overall Accuracy (Higher = Better Utility)")
    ax.set_title("Week 8 Security–Utility Pareto Frontier (Real VeReMi-Extension)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "security_utility_pareto.png", dpi=150)
    plt.close(fig)

    # Paired Wilcoxon tests (soft_dual_0.05 vs baselines)
    stat_rows = []
    for sc in scenarios:
        a = df[(df["scenario"] == sc) & (df["method"] == "soft_dual_0.05")].sort_values("seed")
        pvals, comps = [], []
        for other in ["fedavg", "fltrust_corr", "candidate_a_ovr", "dual_w7_t0.1"]:
            b = df[(df["scenario"] == sc) & (df["method"] == other)].sort_values("seed")
            da = a["overall_acc"].to_numpy() - b["overall_acc"].to_numpy()
            pa = 1.0 if np.allclose(da, 0) else float(wilcoxon(da).pvalue)
            pvals.append(pa)
            comps.append((other, da.mean(), float(da.mean() / (da.std(ddof=1) + 1e-12)), pa))
        ha = _holm(pvals)
        for i, (other, da, de, pa) in enumerate(comps):
            stat_rows.append({"scenario": sc, "vs": other, "diff_acc": round(da, 4), "cohens_d": round(de, 3), "p_val": round(pa, 4), "p_holm": round(float(ha[i]), 4)})
    pd.DataFrame(stat_rows).to_csv(METRICS_DIR / "week8_stats.csv", index=False)


if __name__ == "__main__":
    main()

