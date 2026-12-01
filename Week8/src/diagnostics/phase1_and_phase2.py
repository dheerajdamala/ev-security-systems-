"""Phase 1 (Week 7 Forensic Reproduction) & Phase 2 (Deep Dataset Diagnostics & Plots)."""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA

from data.veremi_pipeline import FEATURE_COLS, assert_no_leakage, load_and_split_pipeline
from utils.reproducibility import load_and_validate_config


DIAG_OUT = Path(r"E:\final\Week8\outputs\diagnostics")
DIAG_OUT.mkdir(parents=True, exist_ok=True)


def run_phase1_forensic():
    print("=== PHASE 1: WEEK 7 FORENSIC REPRODUCTION ===")
    raw = pd.read_csv(r"E:\final\Week7\outputs\metrics\real_veremi_10seed_raw.csv")
    abl = pd.read_csv(r"E:\final\Week7\outputs\metrics\real_veremi_ablation.csv")
    integ = json.loads(Path(r"E:\final\Week7\outputs\metrics\local_veremi_integrity.json").read_text(encoding="utf-8"))

    conf_dirs = len(list(os.scandir(r"E:\final\Week7\outputs\logs\real_confirmatory")))
    abl_dirs = len(list(os.scandir(r"E:\final\Week7\outputs\logs\real_ablation")))
    print(f"CPU logical cores: {os.cpu_count()}")
    print(f"Confirmatory rows: {len(raw)}, log dirs: {conf_dirs}")
    print(f"Ablation rows: {len(abl)}, log dirs: {abl_dirs}")
    print(f"Integrity: raw={integ['total_rows_before_dedup']}, dup_full={integ['dup_full_bsm_tuple']}, unique={integ['unique_rows_after_full_dedup']}, dup_st={integ['dup_sender_sendTime_only']}")

    summary_rows = []
    for (sc, m), g in raw.groupby(["scenario", "method"]):
        summary_rows.append({
            "scenario": sc, "method": m, "n": len(g),
            "acc": round(float(g["overall_acc"].mean()), 4),
            "f1": round(float(g["macro_f1"].mean()), 4),
            "worst_rec": round(float(g["worst_class_recall"].mean()), 4),
            "hon_acc": round(float(g["honest_acceptance_rate"].mean()), 4),
            "mal_acc_mean_heads": round(float(g["malicious_acceptance_rate"].mean()), 4),
            "tgt_head_mal_w": round(float(g["target_head_malicious_weight"].mean()), 4),
        })
    p1_df = pd.DataFrame(summary_rows)
    p1_df.to_csv(DIAG_OUT / "phase1_week7_recalc.csv", index=False)
    print(p1_df.to_string(index=False))


def run_phase2_diagnostics():
    print("\n=== PHASE 2: DEEP DATASET DIAGNOSTICS ===")
    cfg = load_and_validate_config(r"E:\final\Week8\configs\week7_real_veremi.yaml")
    sd = load_and_split_pipeline(cfg)
    assert_no_leakage(sd.train_df, sd.dref_df, sd.test_df)

    # 2.1 Class distribution & per-sender stats
    dist_rows = []
    for part_name, df_p in [("train", sd.train_df), ("d_ref", sd.dref_df), ("test", sd.test_df)]:
        vc = df_p["attackType"].value_counts().sort_index()
        sc_per_cls = df_p.groupby("attackType")["sender"].nunique()
        for c in range(20):
            cnt = int(vc.get(c, 0))
            ns = int(sc_per_cls.get(c, 0))
            dist_rows.append({
                "partition": part_name, "attackType": c,
                "count": cnt, "pct": round(100.0 * cnt / max(1, len(df_p)), 2),
                "unique_senders": ns,
                "mean_samples_per_sender": round(cnt / max(1, ns), 1),
            })
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(DIAG_OUT / "phase2_class_distribution.csv", index=False)

    tr_vc = sd.train_df["attackType"].value_counts()
    imb_ratio = float(tr_vc.max() / max(1, tr_vc.min()))
    print(f"Train class imbalance ratio (max/min): {imb_ratio:.2f} | min={tr_vc.min()}, max={tr_vc.max()}, median={tr_vc.median()}")

    # 2.2 Feature diagnostics on raw (unnormalized) train_df + normalized check
    feat_rows = []
    for col in FEATURE_COLS:
        s = sd.train_df[col].to_numpy(dtype=np.float64)
        q1, q3 = np.percentile(s, [25, 75])
        iqr = q3 - q1
        outliers = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
        feat_rows.append({
            "feature": col,
            "dtype": str(sd.train_df[col].dtype),
            "min": round(float(np.min(s)), 4),
            "max": round(float(np.max(s)), 4),
            "mean": round(float(np.mean(s)), 4),
            "std": round(float(np.std(s)), 4),
            "nans": int(np.isnan(s).sum()),
            "infs": int(np.isinf(s).sum()),
            "is_constant": bool(np.std(s) < 1e-12),
            "iqr_outliers": outliers,
        })
    feat_df = pd.DataFrame(feat_rows)
    feat_df.to_csv(DIAG_OUT / "phase2_feature_stats.csv", index=False)
    print(feat_df.to_string(index=False))

    # 2.4 Plots: Class distribution, Feature correlation, PCA (2D)
    fig, ax = plt.subplots(figsize=(10, 4))
    sns.barplot(data=dist_df[dist_df["partition"] == "train"], x="attackType", y="count", ax=ax, color="steelblue")
    ax.set_title("Train Class Distribution (Real VeReMi-Extension 15K Split)")
    ax.set_ylabel("BSM Count")
    fig.tight_layout()
    fig.savefig(DIAG_OUT / "class_distribution.png", dpi=150)
    plt.close(fig)

    x_tr_norm = (sd.train_df[FEATURE_COLS].to_numpy(dtype=np.float32) - sd.feature_mean) / sd.feature_std
    corr = pd.DataFrame(x_tr_norm, columns=FEATURE_COLS).corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 7})
    ax.set_title("Feature Correlation Matrix (Train Split)")
    fig.tight_layout()
    fig.savefig(DIAG_OUT / "feature_correlation.png", dpi=150)
    plt.close(fig)

    pca = PCA(n_components=2, random_state=42)
    z = pca.fit_transform(x_tr_norm)
    fig, ax = plt.subplots(figsize=(8, 6))
    y_tr = sd.train_df["attackType"].to_numpy()
    sc = ax.scatter(z[:, 0], z[:, 1], c=y_tr, cmap="tab20", s=6, alpha=0.5)
    ax.set_title(f"PCA (2D) of 12 Features (Explained Var: {pca.explained_variance_ratio_.sum():.2%})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    fig.colorbar(sc, ax=ax, label="attackType")
    fig.tight_layout()
    fig.savefig(DIAG_OUT / "pca_2d.png", dpi=150)
    plt.close(fig)
    print("Saved diagnostic plots to", DIAG_OUT)


if __name__ == "__main__":
    run_phase1_forensic()
    run_phase2_diagnostics()

