"""Week 11 Phases 7 & 8: Confirmatory 10-Seed Comparison & Controlled Ablations."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon

from data.temporal_pipeline import load_temporal_veremi_pipeline
from federated.week11_fl import run_week11_fl

VEREMI_15K = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
OUT_DIR = Path(r"E:\final\Week11\outputs")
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
    sd = load_temporal_veremi_pipeline(VEREMI_15K, seed=42, w_seq=5, log_clip=True)

    # Phase 7: Confirmatory (10 seeds 42..51 on S2_BLINDING & S7_POISONEDFL for key methods)
    methods = [
        ("fedavg_gru", dict(opt_mode="none", mu=0.0, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False, use_cb_loss=False, use_sender_support=False, val_select=False)),
        ("fedprox_gru", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False, use_cb_loss=False, use_sender_support=False, val_select=False)),
        ("w9_tri_fltrust", dict(opt_mode="none", mu=0.0, backbone_agg="fltrust", trust_mode="binary_w9", gate_softmax_rows=True, use_cb_loss=False, use_sender_support=False, val_select=False)),
        ("w10_full_minority", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", gate_softmax_rows=True, use_cb_loss=True, use_sender_support=True, val_select=False)),
        ("w11_valsel_best", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", gate_softmax_rows=True, use_cb_loss=True, use_sender_support=True, val_select=True)),
    ]

    p7_rows = []
    for sc in ["S2_BLINDING", "S7_POISONEDFL"]:
        for mname, kw in methods:
            for s in range(42, 52):
                r = run_week11_fl(sd, f"p7_{sc}_{mname}_s{s}", OUT_DIR, seed=s, num_rounds=10, scenario=sc, **kw)
                r["method"] = mname
                p7_rows.append(r)
        pd.DataFrame(p7_rows).to_csv(METRICS_DIR / "phase7_confirmatory_raw.csv", index=False)
        print(f"[Phase 7] {sc} 10-seed done", flush=True)

    df7 = pd.DataFrame(p7_rows)
    t_crit = float(student_t.ppf(0.975, df=9))
    sum_rows = []
    for (sc, m), g in df7.groupby(["scenario", "method"]):
        sum_rows.append({
            "scenario": sc, "method": m,
            "acc_mean": g["overall_acc"].mean(), "acc_std": g["overall_acc"].std(ddof=1),
            "acc_ci95": t_crit * g["overall_acc"].std(ddof=1) / np.sqrt(10),
            "f1_mean": g["macro_f1"].mean(), "wr_mean": g["worst_class_recall"].mean(),
            "hon_acc": g["hon_acc"].mean(), "hon_tgt_w": g["hon_tgt_w"].mean(),
            "tgt_mal_sm": g["tgt_mal_sm"].mean(), "r_cancel": g["r_cancel"].mean(),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(METRICS_DIR / "phase7_confirmatory_summary.csv", index=False)
    print("=== PHASE 7 CONFIRMATORY (10 SEEDS) ===")
    print(sum_df.round(4).to_string(index=False), flush=True)

    stat_rows = []
    for sc in ["S2_BLINDING", "S7_POISONEDFL"]:
        a = df7[(df7["scenario"] == sc) & (df7["method"] == "w11_valsel_best")].sort_values("seed")
        pvals, comps = [], []
        for other in ["fedavg_gru", "fedprox_gru", "w9_tri_fltrust", "w10_full_minority"]:
            b = df7[(df7["scenario"] == sc) & (df7["method"] == other)].sort_values("seed")
            da = a["overall_acc"].to_numpy() - b["overall_acc"].to_numpy()
            pa = 1.0 if np.allclose(da, 0) else float(wilcoxon(da).pvalue)
            pvals.append(pa)
            comps.append((other, da.mean(), float(da.mean() / (da.std(ddof=1) + 1e-12)), pa))
        ha = _holm(pvals)
        for i, (other, da, de, pa) in enumerate(comps):
            stat_rows.append({"scenario": sc, "vs": other, "diff_acc": round(da, 4), "cohens_d": round(de, 3), "p_val": round(pa, 4), "p_holm": round(float(ha[i]), 4)})
    pd.DataFrame(stat_rows).to_csv(METRICS_DIR / "phase7_stats.csv", index=False)

    # Phase 8: Staged Ablations (3 seeds, S2_BLINDING, val_select=True)
    abl_specs = [
        ("no_fedprox", dict(opt_mode="none", mu=0.0)),
        ("no_adaptive_trust", dict(trust_mode="none")),
        ("no_cb_loss", dict(use_cb_loss=False)),
        ("no_sender_support", dict(use_sender_support=False)),
        ("no_fltrust_bb", dict(backbone_agg="fedavg")),
        ("part_0.5", dict(participation_rate=0.5)),
    ]
    abl_rows = []
    for aname, akw in abl_specs:
        for s in [42, 43, 44]:
            r = run_week11_fl(sd, f"p8_{aname}_s{s}", OUT_DIR, seed=s, num_rounds=10, scenario="S2_BLINDING", val_select=True, **akw)
            r["ablation"] = aname
            abl_rows.append(r)
    abl_df = pd.DataFrame(abl_rows).groupby("ablation")[
        ["overall_acc", "macro_f1", "worst_class_recall", "hon_acc", "hon_tgt_w", "tgt_mal_sm", "r_cancel"]
    ].mean().reset_index()
    abl_df.to_csv(METRICS_DIR / "phase8_ablations.csv", index=False)
    print("=== PHASE 8 ABLATIONS (3 SEEDS) ===")
    print(abl_df.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
