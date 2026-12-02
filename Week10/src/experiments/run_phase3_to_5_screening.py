"""Week 10 Phases 3 & 5 Screening: Non-IID Optimization & Minority-Class-Aware Aggregation (GRU W=5, 10 rounds)."""

from pathlib import Path
import pandas as pd

from data.temporal_pipeline import load_temporal_veremi_pipeline
from federated.week10_fl import run_week10_fl

VEREMI_15K = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
OUT_DIR = Path(r"E:\final\Week10\outputs")
METRICS_DIR = OUT_DIR / "metrics"


def main():
    sd = load_temporal_veremi_pipeline(VEREMI_15K, seed=42, w_seq=5, log_clip=True)
    seeds = [42, 43, 44]
    scenarios = ["NONE", "S2_BLINDING"]

    # Phase 3: Non-IID optimization baselines
    p3_configs = [
        ("fedavg_gru", dict(opt_mode="none", mu=0.0, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False)),
        ("fedprox_mu0.001", dict(opt_mode="fedprox", mu=0.001, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False)),
        ("fedprox_mu0.01", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False)),
        ("fedprox_mu0.05", dict(opt_mode="fedprox", mu=0.05, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False)),
        ("scaffold_gru", dict(opt_mode="scaffold", mu=0.0, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False)),
        ("w9_tri_state", dict(opt_mode="none", mu=0.0, backbone_agg="coord_median", trust_mode="binary_w9", gate_softmax_rows=True)),
        ("w9_tri_fltrust", dict(opt_mode="none", mu=0.0, backbone_agg="fltrust", trust_mode="binary_w9", gate_softmax_rows=True)),
    ]
    p3_rows = []
    for sc in scenarios:
        for name, kw in p3_configs:
            for s in seeds:
                res = run_week10_fl(
                    sd, f"p3_{sc}_{name}_s{s}", OUT_DIR,
                    seed=s, arch="gru", hidden_dim=128, num_rounds=10, local_epochs=2,
                    scenario=sc, **kw,
                )
                res["method"] = name
                p3_rows.append(res)
    df_p3 = pd.DataFrame(p3_rows)
    df_p3.to_csv(METRICS_DIR / "phase3_noniid_raw.csv", index=False)
    p3_sum = df_p3.groupby(["scenario", "method"])[
        ["overall_acc", "macro_f1", "worst_class_recall", "hon_acc", "hon_tgt_w", "tgt_mal_sm", "r_cancel"]
    ].mean().reset_index()
    p3_sum.to_csv(METRICS_DIR / "phase3_noniid_summary.csv", index=False)
    print("=== PHASE 3 NON-IID OPTIMIZATION (3 SEEDS, GRU W=5, 10 ROUNDS) ===")
    print(p3_sum.round(4).to_string(index=False), flush=True)

    # Phase 5: Minority-Class-Aware Aggregation Screening
    p5_configs = [
        ("w10_adaptive_base", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", use_cb_loss=False, use_sender_support=False)),
        ("w10_cb_loss", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", use_cb_loss=True, use_sender_support=False)),
        ("w10_sender_sup", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", use_cb_loss=False, use_sender_support=True)),
        ("w10_full_minority", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", use_cb_loss=True, use_sender_support=True)),
    ]
    p5_rows = []
    for sc in scenarios:
        for name, kw in p5_configs:
            for s in seeds:
                res = run_week10_fl(
                    sd, f"p5_{sc}_{name}_s{s}", OUT_DIR,
                    seed=s, arch="gru", hidden_dim=128, num_rounds=10, local_epochs=2,
                    scenario=sc, **kw,
                )
                res["method"] = name
                p5_rows.append(res)
    df_p5 = pd.DataFrame(p5_rows)
    df_p5.to_csv(METRICS_DIR / "phase5_minority_raw.csv", index=False)
    p5_sum = df_p5.groupby(["scenario", "method"])[
        ["overall_acc", "macro_f1", "worst_class_recall", "hon_acc", "hon_tgt_w", "tgt_mal_sm", "r_cancel"]
    ].mean().reset_index()
    p5_sum.to_csv(METRICS_DIR / "phase5_minority_summary.csv", index=False)
    print("=== PHASE 5 MINORITY-AWARE AGGREGATION (3 SEEDS, GRU W=5, 10 ROUNDS) ===")
    print(p5_sum.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
