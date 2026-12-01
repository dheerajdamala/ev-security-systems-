"""Create sender-disjoint 15k-row real VeReMi-Extension subset and run 10-seed confirmatory + ablations."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon

from experiments.run_fl import run_experiment


os.environ["LOKY_MAX_CPU_COUNT"] = "4"
SRC_CSV = Path(r"E:\final\Week7\outputs\metrics\real_veremi_working.csv.gz")
SUB_CSV = Path(r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz")
CFG_PATH = r"E:\final\Week7\configs\week7_real_veremi.yaml"
OUT_ROOT = Path(r"E:\final\Week7\outputs\logs\real_confirmatory")
METRICS_DIR = Path(r"E:\final\Week7\outputs\metrics")
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def build_15k_subset():
    if SUB_CSV.exists():
        return
    df = pd.read_csv(SRC_CSV, compression="gzip")
    parts = []
    # Keep 500 attack rows/class (300 train, 100 d_ref, 100 test) and 5,500 normal rows (3,300/1,100/1,100)
    for part, n_norm, n_atk in [("train", 3300, 300), ("d_ref", 1100, 100), ("test", 1100, 100)]:
        sub_p = df[df["partition"] == part]
        parts.append(sub_p[sub_p["attackType"] == 0].iloc[:n_norm])
        for c in range(1, 20):
            parts.append(sub_p[sub_p["attackType"] == c].iloc[:n_atk])
    out = pd.concat(parts, ignore_index=True)
    tr_s = set(out[out["partition"] == "train"]["sender"])
    dr_s = set(out[out["partition"] == "d_ref"]["sender"])
    te_s = set(out[out["partition"] == "test"]["sender"])
    assert tr_s.isdisjoint(dr_s) and tr_s.isdisjoint(te_s) and dr_s.isdisjoint(te_s)
    out.to_csv(SUB_CSV, index=False, compression="gzip")
    print(f"Built {SUB_CSV}: {len(out)} rows, senders={len(tr_s)}/{len(dr_s)}/{len(te_s)}")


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
    build_15k_subset()
    seeds_10 = list(range(42, 52))
    scenarios = ["NONE", "S2_BLINDING", "S3_TF_REPUTATION", "S6_COMBINED"]
    methods = [
        ("confidence_calibrated", {"aggregator": "class_conditioned", "trust_mode": "confidence_calibrated", "backbone_agg": "coord_median", "tau_conf": 0.1}),
        ("candidate_a_ovr", {"aggregator": "class_conditioned", "trust_mode": "candidate_a_ovr", "backbone_agg": "coord_median"}),
        ("global_rep", {"aggregator": "global_rep"}),
        ("lfighter", {"aggregator": "lfighter"}),
        ("fedavg", {"aggregator": "fedavg"}),
    ]

    rows = []
    for sc in scenarios:
        for mname, tov in methods:
            for seed in seeds_10:
                log_dir = OUT_ROOT / f"{sc}_{mname}_s{seed}"
                ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
                res = run_experiment(
                    CFG_PATH,
                    str(log_dir),
                    overrides={
                        "experiment": {"seed": seed, "num_rounds": 8},
                        "data": {"veremi_path": str(SUB_CSV)},
                        "trust": tov,
                        "attack": {"scenario": sc, "ref_malicious_fraction": ref_mal},
                    },
                )
                last = json.loads((log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
                rows.append({
                    "scenario": sc, "method": mname, "seed": seed,
                    "overall_acc": res["overall_acc"], "macro_f1": res["macro_f1"],
                    "worst_class_recall": res["worst_class_recall"],
                    "honest_acceptance_rate": last["honest_acceptance_rate"],
                    "malicious_acceptance_rate": last["malicious_acceptance_rate"],
                    "target_head_malicious_weight": last["target_head_malicious_weight"],
                    "agg_time_s": last["agg_time_s"],
                })

    # Also run original, fltrust_corr, and S7_POISONEDFL on 3 seeds (42..44) for completeness
    extra_runs = [
        ("NONE", "original", {"aggregator": "class_conditioned", "trust_mode": "original", "backbone_agg": "uniform_clipped"}),
        ("NONE", "fltrust_corr", {"aggregator": "fltrust"}),
        ("S2_BLINDING", "original", {"aggregator": "class_conditioned", "trust_mode": "original", "backbone_agg": "uniform_clipped"}),
        ("S2_BLINDING", "fltrust_corr", {"aggregator": "fltrust"}),
        ("S7_POISONEDFL", "confidence_calibrated", {"aggregator": "class_conditioned", "trust_mode": "confidence_calibrated", "backbone_agg": "coord_median", "tau_conf": 0.1}),
        ("S7_POISONEDFL", "fedavg", {"aggregator": "fedavg"}),
    ]
    for sc, mname, tov in extra_runs:
        for seed in [42, 43, 44]:
            log_dir = OUT_ROOT / f"extra_{sc}_{mname}_s{seed}"
            res = run_experiment(
                CFG_PATH, str(log_dir),
                overrides={"experiment": {"seed": seed, "num_rounds": 8}, "data": {"veremi_path": str(SUB_CSV)}, "trust": tov, "attack": {"scenario": sc}},
            )
            last = json.loads((log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            rows.append({
                "scenario": sc, "method": mname, "seed": seed,
                "overall_acc": res["overall_acc"], "macro_f1": res["macro_f1"],
                "worst_class_recall": res["worst_class_recall"],
                "honest_acceptance_rate": last["honest_acceptance_rate"],
                "malicious_acceptance_rate": last["malicious_acceptance_rate"],
                "target_head_malicious_weight": last["target_head_malicious_weight"],
                "agg_time_s": last["agg_time_s"],
            })

    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "real_veremi_10seed_raw.csv", index=False)

    # 10-seed statistical tests (confidence_calibrated vs others)
    stat_rows = []
    df10 = df[df["seed"].isin(seeds_10) & df["scenario"].isin(scenarios)]
    for sc in scenarios:
        a = df10[(df10["scenario"] == sc) & (df10["method"] == "confidence_calibrated")].sort_values("seed")
        p_accs, p_f1s, comps = [], [], []
        for other in ["candidate_a_ovr", "global_rep", "lfighter", "fedavg"]:
            b = df10[(df10["scenario"] == sc) & (df10["method"] == other)].sort_values("seed")
            da = a["overall_acc"].to_numpy() - b["overall_acc"].to_numpy()
            df1 = a["macro_f1"].to_numpy() - b["macro_f1"].to_numpy()
            pa = 1.0 if np.allclose(da, 0) else float(wilcoxon(da).pvalue)
            pf = 1.0 if np.allclose(df1, 0) else float(wilcoxon(df1).pvalue)
            d_eff = float(da.mean() / (da.std(ddof=1) + 1e-12))
            p_accs.append(pa); p_f1s.append(pf)
            comps.append((other, da.mean(), df1.mean(), d_eff, pa, pf))
        ha, hf = _holm(p_accs), _holm(p_f1s)
        for i, (other, da, df1, de, pa, pf) in enumerate(comps):
            stat_rows.append({
                "scenario": sc, "vs": other,
                "diff_acc": round(da, 4), "cohens_d_acc": round(de, 3), "p_acc": round(pa, 4), "p_acc_holm": round(float(ha[i]), 4),
                "diff_f1": round(df1, 4), "p_f1": round(pf, 4), "p_f1_holm": round(float(hf[i]), 4),
            })
    pd.DataFrame(stat_rows).to_csv(METRICS_DIR / "real_veremi_10seed_stats.csv", index=False)

    # Summary
    sum_df = df.groupby(["scenario", "method"]).agg(
        n=("seed", "count"),
        acc=("overall_acc", "mean"), acc_sd=("overall_acc", "std"),
        f1=("macro_f1", "mean"), wr=("worst_class_recall", "mean"),
        hon=("honest_acceptance_rate", "mean"), mal=("malicious_acceptance_rate", "mean"),
        tgt_mal=("target_head_malicious_weight", "mean"),
    ).reset_index()
    sum_df.to_csv(METRICS_DIR / "real_veremi_summary.csv", index=False)
    print(sum_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

