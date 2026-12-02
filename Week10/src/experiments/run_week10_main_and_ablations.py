"""Week 10 Phases 7-10: Main 5-Scenario Comparison, 10-Seed Confirmatory, Ablations & Stats."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon

from data.temporal_pipeline import load_temporal_veremi_pipeline
from federated.week10_fl import run_week10_fl

VEREMI_15K = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
OUT_DIR = Path(r"E:\final\Week10\outputs")
METRICS_DIR = OUT_DIR / "metrics"
PLOTS_DIR = OUT_DIR / "plots"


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
    sd_w5 = load_temporal_veremi_pipeline(VEREMI_15K, seed=42, w_seq=5, log_clip=True)
    sd_w1 = load_temporal_veremi_pipeline(VEREMI_15K, seed=42, w_seq=1, log_clip=True)

    scenarios = ["NONE", "S2_BLINDING", "S3_TF_REPUTATION", "S6_COMBINED", "S7_POISONEDFL"]
    methods = [
        ("fedavg_gru", dict(opt_mode="none", mu=0.0, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False, use_cb_loss=False, use_sender_support=False)),
        ("fltrust_gru", dict(opt_mode="none", mu=0.0, backbone_agg="fltrust", trust_mode="none", gate_softmax_rows=False, use_cb_loss=False, use_sender_support=False)),
        ("w9_tri_fltrust", dict(opt_mode="none", mu=0.0, backbone_agg="fltrust", trust_mode="binary_w9", gate_softmax_rows=True, use_cb_loss=False, use_sender_support=False)),
        ("w10_adaptive_trust", dict(opt_mode="none", mu=0.0, backbone_agg="fltrust", trust_mode="adaptive_3state", gate_softmax_rows=True, use_cb_loss=False, use_sender_support=False)),
        ("w10_adaptive_fedprox", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", gate_softmax_rows=True, use_cb_loss=False, use_sender_support=False)),
        ("w10_full_minority", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", gate_softmax_rows=True, use_cb_loss=True, use_sender_support=True)),
    ]

    raw_rows = []
    done = 0
    total_main = len(scenarios) * len(methods) * 3
    for sc in scenarios:
        ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
        for mname, kw in methods:
            for s in [42, 43, 44]:
                res = run_week10_fl(
                    sd_w5, f"main_{sc}_{mname}_s{s}", OUT_DIR,
                    seed=s, arch="gru", hidden_dim=128, num_rounds=10, local_epochs=2,
                    scenario=sc, ref_mal_frac=ref_mal, save_ckpt=(s == 42), **kw,
                )
                res["method"] = mname
                raw_rows.append(res)
                done += 1
                if done % 15 == 0:
                    print(f"[Main 3-seed] {done}/{total_main} completed", flush=True)
                    pd.DataFrame(raw_rows).to_csv(METRICS_DIR / "week10_main_raw_partial.csv", index=False)

    # 10-seed confirmatory on S2_BLINDING & S7_POISONEDFL (seeds 45..51)
    conf_methods = {"fedavg_gru", "fltrust_gru", "w9_tri_fltrust", "w10_full_minority"}
    for sc in ["S2_BLINDING", "S7_POISONEDFL"]:
        for mname, kw in methods:
            if mname not in conf_methods:
                continue
            for s in [45, 46, 47, 48, 49, 50, 51]:
                res = run_week10_fl(
                    sd_w5, f"conf_{sc}_{mname}_s{s}", OUT_DIR,
                    seed=s, arch="gru", hidden_dim=128, num_rounds=10, local_epochs=2,
                    scenario=sc, ref_mal_frac=0.0, save_ckpt=False, **kw,
                )
                res["method"] = mname
                raw_rows.append(res)
        pd.DataFrame(raw_rows).to_csv(METRICS_DIR / "week10_main_raw_partial.csv", index=False)
        print(f"[Confirmatory 10-seed] {sc} completed", flush=True)

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(METRICS_DIR / "week10_main_raw.csv", index=False)

    # 3-seed summary across all 5 scenarios
    df_3 = df_raw[df_raw["seed"].isin([42, 43, 44])]
    sum_3 = df_3.groupby(["scenario", "method"])[
        ["overall_acc", "macro_f1", "worst_class_recall", "hon_acc", "hon_tgt_w", "mal_acc", "tgt_mal_ovr", "tgt_mal_sm", "asr", "r_cancel"]
    ].mean().reset_index()
    sum_3.to_csv(METRICS_DIR / "week10_main_summary_3seed.csv", index=False)
    print("=== WEEK 10 MAIN SUMMARY (3 SEEDS, ALL 5 SCENARIOS) ===")
    print(sum_3.round(4).to_string(index=False), flush=True)

    # 10-seed confirmatory summary & Wilcoxon + Holm
    df_10 = df_raw[df_raw["scenario"].isin(["S2_BLINDING", "S7_POISONEDFL"]) & df_raw["method"].isin(conf_methods)]
    t_crit = float(student_t.ppf(0.975, df=9))
    sum_10_rows = []
    for (sc, m), g in df_10.groupby(["scenario", "method"]):
        sum_10_rows.append({
            "scenario": sc, "method": m,
            "acc_mean": g["overall_acc"].mean(), "acc_ci95": t_crit * g["overall_acc"].std(ddof=1) / np.sqrt(10),
            "f1_mean": g["macro_f1"].mean(), "wr_mean": g["worst_class_recall"].mean(),
            "hon_acc": g["hon_acc"].mean(), "hon_tgt_w": g["hon_tgt_w"].mean(),
            "tgt_mal_sm": g["tgt_mal_sm"].mean(), "r_cancel": g["r_cancel"].mean(),
        })
    sum_10 = pd.DataFrame(sum_10_rows)
    sum_10.to_csv(METRICS_DIR / "week10_confirmatory_10seed.csv", index=False)
    print("=== WEEK 10 CONFIRMATORY (10 SEEDS) ===")
    print(sum_10.round(4).to_string(index=False), flush=True)

    stat_rows = []
    for sc in ["S2_BLINDING", "S7_POISONEDFL"]:
        a = df_10[(df_10["scenario"] == sc) & (df_10["method"] == "w10_full_minority")].sort_values("seed")
        pvals, comps = [], []
        for other in ["fedavg_gru", "fltrust_gru", "w9_tri_fltrust"]:
            b = df_10[(df_10["scenario"] == sc) & (df_10["method"] == other)].sort_values("seed")
            da = a["overall_acc"].to_numpy() - b["overall_acc"].to_numpy()
            pa = 1.0 if np.allclose(da, 0) else float(wilcoxon(da).pvalue)
            pvals.append(pa)
            comps.append((other, da.mean(), float(da.mean() / (da.std(ddof=1) + 1e-12)), pa))
        ha = _holm(pvals)
        for i, (other, da, de, pa) in enumerate(comps):
            stat_rows.append({"scenario": sc, "vs": other, "diff_acc": round(da, 4), "cohens_d": round(de, 3), "p_val": round(pa, 4), "p_holm": round(float(ha[i]), 4)})
    pd.DataFrame(stat_rows).to_csv(METRICS_DIR / "week10_stats.csv", index=False)

    # Pareto Plot
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for sc, marker in [("S2_BLINDING", "o"), ("S7_POISONEDFL", "^")]:
        sub = sum_10[sum_10["scenario"] == sc]
        for _, r in sub.iterrows():
            ax.scatter(r["tgt_mal_sm"], r["acc_mean"], marker=marker, s=100)
            ax.annotate(f"{r['method']} ({sc[:2]})", (r["tgt_mal_sm"] + 0.01, r["acc_mean"]), fontsize=8)
    ax.set_xlabel("Target-Class Malicious Weight (Lower = More Secure)")
    ax.set_ylabel("Overall Accuracy (Higher = Better Utility)")
    ax.set_title("Week 10 GRU W=5 Security-Utility Pareto Frontier (10-Seed Confirmatory)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "week10_security_utility_pareto.png", dpi=150)
    plt.close(fig)

    # Phase 9 Ablations (3 seeds, S2_BLINDING)
    abl_specs = [
        ("A_disable_adaptive_trust", sd_w5, dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="none", use_cb_loss=True, use_sender_support=True)),
        ("B_binary_w9_trust", sd_w5, dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="binary_w9", use_cb_loss=True, use_sender_support=True)),
        ("C_no_neg_evidence", sd_w5, dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_no_neg", use_cb_loss=True, use_sender_support=True)),
        ("D_no_pos_evidence", sd_w5, dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_no_pos", use_cb_loss=True, use_sender_support=True)),
        ("E_disable_fedprox", sd_w5, dict(opt_mode="none", mu=0.0, backbone_agg="fltrust", trust_mode="adaptive_3state", use_cb_loss=True, use_sender_support=True)),
        ("F_disable_cb_loss", sd_w5, dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", use_cb_loss=False, use_sender_support=True)),
        ("G_disable_sender_sup", sd_w5, dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", use_cb_loss=True, use_sender_support=False)),
        ("H_W1_single_frame", sd_w1, dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", use_cb_loss=True, use_sender_support=True)),
        ("J_fedavg_backbone", sd_w5, dict(opt_mode="fedprox", mu=0.01, backbone_agg="fedavg", trust_mode="adaptive_3state", use_cb_loss=True, use_sender_support=True)),
    ]
    abl_rows = []
    for aname, sd_use, kw in abl_specs:
        for s in [42, 43, 44]:
            res = run_week10_fl(
                sd_use, f"abl_{aname}_s{s}", OUT_DIR,
                seed=s, arch="gru", hidden_dim=128, num_rounds=10, local_epochs=2,
                scenario="S2_BLINDING", save_ckpt=False, **kw,
            )
            res["ablation"] = aname
            abl_rows.append(res)
    abl_sum = pd.DataFrame(abl_rows).groupby("ablation")[
        ["overall_acc", "macro_f1", "worst_class_recall", "hon_acc", "hon_tgt_w", "tgt_mal_sm", "r_cancel"]
    ].mean().reset_index()
    abl_sum.to_csv(METRICS_DIR / "week10_ablations.csv", index=False)
    print("=== WEEK 10 ABLATIONS (3 SEEDS, S2_BLINDING) ===")
    print(abl_sum.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
