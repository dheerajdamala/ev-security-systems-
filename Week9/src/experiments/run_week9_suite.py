"""Week 9 Phases 6-9: Centralized Upper Bound, Hybrid FL Baselines, Pareto, Ablations & Stats."""

import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import t as student_t, wilcoxon
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from data.temporal_pipeline import load_temporal_veremi_pipeline
from federated.hybrid_fl import run_hybrid_fl_experiment
from models.hybrid_temporal_model import HybridTemporalV2XModel, compute_hybrid_loss
from utils.reproducibility import set_global_seed

os.environ["LOKY_MAX_CPU_COUNT"] = "4"
VEREMI_15K = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
OUT_DIR = Path(r"E:\final\Week9\outputs")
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


def run_centralized_baselines(sd):
    rows = []
    configs = [
        ("cent_mlp_sm_only", "mlp", 0.0, False, True, "softmax"),
        ("cent_mlp_hybrid", "mlp", 0.5, False, True, "softmax"),
        ("cent_mlp_hybrid_cw", "mlp", 0.5, True, True, "softmax"),
        ("cent_cnn_hybrid", "cnn", 0.5, False, True, "softmax"),
        ("cent_gru_hybrid", "gru", 0.5, False, True, "softmax"),
    ]
    ce_w_base = None
    counts = np.bincount(sd.train_y, minlength=20).astype(np.float32)
    w = np.clip(np.sqrt(counts.sum() / np.maximum(1.0, counts)) / np.sqrt(counts.sum() / np.maximum(1.0, counts)).mean(), 0.25, 4.0)
    ce_w_tensor = torch.tensor(w, dtype=torch.float32)

    for name, arch, lam, use_cw, use_sm, pmode in configs:
        set_global_seed(42)
        m = HybridTemporalV2XModel(in_dim=12, w_seq=5, hidden_dim=128, num_total_classes=20, arch=arch)
        opt = torch.optim.Adam(m.parameters(), lr=0.005)
        loader = DataLoader(
            TensorDataset(torch.tensor(sd.train_x, dtype=torch.float32), torch.tensor(sd.train_y, dtype=torch.long)),
            batch_size=256, shuffle=True,
        )
        cw = ce_w_tensor if use_cw else ce_w_base
        t0 = time.perf_counter()
        for _ in range(15):
            m.train()
            for xb, yb in loader:
                opt.zero_grad()
                out = m.forward_all(xb)
                loss, _, _ = compute_hybrid_loss(out, yb, lam_ovr=lam, ce_weights=cw, use_softmax=use_sm, model=m)
                loss.backward()
                opt.step()
        tr_t = time.perf_counter() - t0
        m.eval()
        with torch.no_grad():
            yp = m.predict_classes(torch.tensor(sd.test_x, dtype=torch.float32), mode=pmode).numpy()
        labels = list(range(20))
        recs = recall_score(sd.test_y, yp, labels=labels, average=None, zero_division=0)
        rows.append({
            "model": name, "arch": arch, "lam_ovr": lam, "class_weighted": use_cw,
            "acc": round(float(accuracy_score(sd.test_y, yp)), 4),
            "macro_f1": round(float(f1_score(sd.test_y, yp, labels=labels, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(sd.test_y, yp, labels=labels, average="weighted", zero_division=0)), 4),
            "worst_class_recall": round(float(np.min(recs[1:])), 4),
            "nonzero_attack_classes": int((recs[1:] > 0).sum()),
            "train_time_s": round(tr_t, 2),
        })
    df_c = pd.DataFrame(rows)
    df_c.to_csv(METRICS_DIR / "week9_centralized_baselines.csv", index=False)
    print("=== CENTRALIZED W=5 BASELINES ===")
    print(df_c.to_string(index=False), flush=True)


def main():
    sd_w5 = load_temporal_veremi_pipeline(VEREMI_15K, seed=42, w_seq=5, log_clip=True)
    sd_w1 = load_temporal_veremi_pipeline(VEREMI_15K, seed=42, w_seq=1, log_clip=True)

    run_centralized_baselines(sd_w5)

    # Phase 6 & 7: 5-seed across all 5 scenarios x 8 methods (+ 5 extra seeds for S2 & S7 confirmatory 10-seed)
    scenarios = ["NONE", "S2_BLINDING", "S3_TF_REPUTATION", "S6_COMBINED", "S7_POISONEDFL"]
    methods = [
        ("fedavg_sm_only", dict(agg_mode="fedavg_sm_only", lam_ovr=0.0, backbone_agg="fedavg", gate_softmax_rows=False)),
        ("fedavg_full", dict(agg_mode="fedavg_full", lam_ovr=0.5, backbone_agg="fedavg", gate_softmax_rows=False)),
        ("fltrust_temporal", dict(agg_mode="fltrust_temporal", lam_ovr=0.5, backbone_agg="fltrust", gate_softmax_rows=False)),
        ("hybrid_ungated", dict(agg_mode="hybrid_ungated", lam_ovr=0.5, backbone_agg="coord_median", gate_softmax_rows=True)),
        ("hybrid_hard_w7", dict(agg_mode="hybrid_hard_w7", lam_ovr=0.5, backbone_agg="coord_median", tau_conf=0.1, gate_softmax_rows=True)),
        ("hybrid_soft_w8", dict(agg_mode="hybrid_soft_w8", lam_ovr=0.5, backbone_agg="coord_median", tau_conf=0.05, neg_tol=0.05, gate_softmax_rows=True)),
        ("hybrid_tri_state", dict(agg_mode="hybrid_tri_state", lam_ovr=0.5, backbone_agg="coord_median", tau_conf=0.05, neg_tol=0.05, gate_softmax_rows=True)),
        ("hybrid_tri_fltrust", dict(agg_mode="hybrid_tri_state", lam_ovr=0.5, backbone_agg="fltrust", tau_conf=0.05, neg_tol=0.05, gate_softmax_rows=True)),
    ]

    raw_rows = []
    total_main = len(scenarios) * len(methods) * 5
    done = 0
    for sc in scenarios:
        ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
        for mname, mkw in methods:
            for seed in [42, 43, 44, 45, 46]:
                res = run_hybrid_fl_experiment(
                    sd_w5, run_id=f"{sc}_{mname}_s{seed}", out_dir=OUT_DIR,
                    seed=seed, arch="mlp", hidden_dim=128, num_rounds=6, local_epochs=2,
                    scenario=sc, ref_mal_frac=ref_mal, save_ckpt=(seed == 42), **mkw,
                )
                res["method"] = mname
                raw_rows.append(res)
                done += 1
                if done % 25 == 0:
                    print(f"[Main 5-seed] {done}/{total_main} completed", flush=True)

    # Extra 5 seeds (47..51) for 10-seed confirmatory comparison on S2_BLINDING & S7_POISONEDFL
    conf_methods = {"fedavg_full", "fltrust_temporal", "hybrid_ungated", "hybrid_soft_w8", "hybrid_tri_state", "hybrid_tri_fltrust"}
    for sc in ["S2_BLINDING", "S7_POISONEDFL"]:
        for mname, mkw in methods:
            if mname not in conf_methods:
                continue
            for seed in [47, 48, 49, 50, 51]:
                res = run_hybrid_fl_experiment(
                    sd_w5, run_id=f"{sc}_{mname}_s{seed}", out_dir=OUT_DIR,
                    seed=seed, arch="mlp", hidden_dim=128, num_rounds=6, local_epochs=2,
                    scenario=sc, ref_mal_frac=0.0, save_ckpt=False, **mkw,
                )
                res["method"] = mname
                raw_rows.append(res)

    df_raw = pd.DataFrame(raw_rows)
    df_raw.to_csv(METRICS_DIR / "week9_fl_raw.csv", index=False)

    # 5-seed summary across all 5 scenarios
    df_5 = df_raw[df_raw["seed"].isin([42, 43, 44, 45, 46])]
    t_crit = float(student_t.ppf(0.975, df=4))
    sum_rows = []
    for (sc, m), g in df_5.groupby(["scenario", "method"]):
        sum_rows.append({
            "scenario": sc, "method": m,
            "acc_mean": g["overall_acc"].mean(), "acc_ci95": t_crit * g["overall_acc"].std(ddof=1) / np.sqrt(len(g)),
            "f1_mean": g["macro_f1"].mean(), "wr_mean": g["worst_class_recall"].mean(),
            "hon_acc": g["honest_acc"].mean(), "mal_acc": g["mal_acc"].mean(),
            "tgt_mal_ovr": g["tgt_mal_w_ovr"].mean(), "tgt_mal_sm": g["tgt_mal_w_sm"].mean(),
            "asr_mean": g["asr"].mean(), "cancel_ratio": g["cancellation_ratio"].mean(),
        })
    sum_df = pd.DataFrame(sum_rows)
    sum_df.to_csv(METRICS_DIR / "week9_fl_summary_5seed.csv", index=False)
    print("=== WEEK 9 FL SUMMARY (5 SEEDS) ===")
    print(sum_df.round(4).to_string(index=False), flush=True)

    # Pareto Plot
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for sc, marker in [("S2_BLINDING", "o"), ("S7_POISONEDFL", "^")]:
        sub = sum_df[sum_df["scenario"] == sc]
        for _, r in sub.iterrows():
            ax.scatter(r["tgt_mal_sm"], r["acc_mean"], marker=marker, s=90)
            ax.annotate(f"{r['method']} ({sc[:2]})", (r["tgt_mal_sm"] + 0.01, r["acc_mean"]), fontsize=7)
    ax.set_xlabel("Target-Class Softmax Malicious Weight (Lower = More Secure)")
    ax.set_ylabel("Overall Accuracy (Higher = Better Utility)")
    ax.set_title("Week 9 Hybrid Temporal FL Security-Utility Pareto Frontier")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "week9_security_utility_pareto.png", dpi=150)
    plt.close(fig)

    # Phase 9: Paired Wilcoxon + Holm-Bonferroni (5-seed all scenarios + 10-seed S2/S7)
    stat_rows = []
    for sc in scenarios:
        a = df_5[(df_5["scenario"] == sc) & (df_5["method"] == "hybrid_tri_state")].sort_values("seed")
        pvals, comps = [], []
        for other in ["fedavg_full", "fltrust_temporal", "hybrid_ungated", "hybrid_soft_w8"]:
            b = df_5[(df_5["scenario"] == sc) & (df_5["method"] == other)].sort_values("seed")
            da = a["overall_acc"].to_numpy() - b["overall_acc"].to_numpy()
            pa = 1.0 if np.allclose(da, 0) else float(wilcoxon(da).pvalue)
            pvals.append(pa)
            comps.append((other, da.mean(), float(da.mean() / (da.std(ddof=1) + 1e-12)), pa))
        ha = _holm(pvals)
        for i, (other, da, de, pa) in enumerate(comps):
            stat_rows.append({"eval": "5seed", "scenario": sc, "vs": other, "diff_acc": round(da, 4), "cohens_d": round(de, 3), "p_val": round(pa, 4), "p_holm": round(float(ha[i]), 4)})

    for sc in ["S2_BLINDING", "S7_POISONEDFL"]:
        a = df_raw[(df_raw["scenario"] == sc) & (df_raw["method"] == "hybrid_tri_state")].sort_values("seed")
        pvals, comps = [], []
        for other in ["fedavg_full", "fltrust_temporal", "hybrid_ungated", "hybrid_soft_w8"]:
            b = df_raw[(df_raw["scenario"] == sc) & (df_raw["method"] == other)].sort_values("seed")
            da = a["overall_acc"].to_numpy() - b["overall_acc"].to_numpy()
            pa = 1.0 if np.allclose(da, 0) else float(wilcoxon(da).pvalue)
            pvals.append(pa)
            comps.append((other, da.mean(), float(da.mean() / (da.std(ddof=1) + 1e-12)), pa))
        ha = _holm(pvals)
        for i, (other, da, de, pa) in enumerate(comps):
            stat_rows.append({"eval": "10seed", "scenario": sc, "vs": other, "diff_acc": round(da, 4), "cohens_d": round(de, 3), "p_val": round(pa, 4), "p_holm": round(float(ha[i]), 4)})
    pd.DataFrame(stat_rows).to_csv(METRICS_DIR / "week9_stats.csv", index=False)

    # Phase 8: Staged Ablations (3 seeds: 42, 43, 44)
    abl_specs = [
        ("A_W1_single_frame", sd_w1, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", lam_ovr=0.5)),
        ("B_W5_temporal_ref", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", lam_ovr=0.5)),
        ("D_no_softmax_ovr_only", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", lam_ovr=1.0, use_softmax=False, pred_mode="ovr", gate_softmax_rows=False)),
        ("F_no_neg_gate", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", neg_tol=1.0)),
        ("G_no_pos_gate", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", tau_conf=-1.0)),
        ("H_lam_0.1", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", lam_ovr=0.1)),
        ("H_lam_1.0", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", lam_ovr=1.0)),
        ("H_detached_ovr", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", lam_ovr=0.5, detach_ovr_backbone=True)),
        ("I_arch_cnn", sd_w5, "S2_BLINDING", dict(arch="cnn", agg_mode="hybrid_tri_state", backbone_agg="coord_median", lam_ovr=0.5)),
        ("I_arch_gru", sd_w5, "S2_BLINDING", dict(arch="gru", agg_mode="hybrid_tri_state", backbone_agg="coord_median", lam_ovr=0.5)),
        ("J_split_fedavg_bb", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="fedavg", lam_ovr=0.5)),
        ("CW_class_weighted_ce", sd_w5, "S2_BLINDING", dict(arch="mlp", agg_mode="hybrid_tri_state", backbone_agg="coord_median", use_class_weights=True)),
    ]
    abl_rows = []
    for aname, sd_use, sc, akw in abl_specs:
        for seed in [42, 43, 44]:
            res = run_hybrid_fl_experiment(
                sd_use, run_id=f"abl_{aname}_s{seed}", out_dir=OUT_DIR,
                seed=seed, hidden_dim=128, num_rounds=6, local_epochs=2,
                scenario=sc, save_ckpt=False, **akw,
            )
            res["ablation"] = aname
            abl_rows.append(res)
    abl_df = pd.DataFrame(abl_rows).groupby("ablation")[
        ["overall_acc", "macro_f1", "worst_class_recall", "honest_acc", "tgt_mal_w_ovr", "tgt_mal_w_sm"]
    ].mean().reset_index()
    abl_df.to_csv(METRICS_DIR / "week9_ablations.csv", index=False)
    print("=== WEEK 9 ABLATIONS (3 SEEDS, S2_BLINDING) ===")
    print(abl_df.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

