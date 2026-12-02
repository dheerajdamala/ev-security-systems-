"""Week 11 Phases 2-6: Convergence, Non-IID Generalization, Adversarial Stress, Scalability & Calibration."""

from pathlib import Path
import pandas as pd

from data.temporal_pipeline import load_temporal_veremi_pipeline
from federated.week11_fl import run_week11_fl

VEREMI_15K = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
OUT_DIR = Path(r"E:\final\Week11\outputs")
METRICS_DIR = OUT_DIR / "metrics"


def main():
    sd = load_temporal_veremi_pipeline(VEREMI_15K, seed=42, w_seq=5, log_clip=True)

    # Phase 2: Convergence horizons (6, 10, 15, 20 rounds)
    p2_rows = []
    p2_cfgs = [
        ("fedavg_gru", dict(opt_mode="none", mu=0.0, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False, use_cb_loss=False, use_sender_support=False)),
        ("fedprox_gru", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fedavg", trust_mode="none", gate_softmax_rows=False, use_cb_loss=False, use_sender_support=False)),
        ("w10_full_minority", dict(opt_mode="fedprox", mu=0.01, backbone_agg="fltrust", trust_mode="adaptive_3state", gate_softmax_rows=True, use_cb_loss=True, use_sender_support=True)),
    ]
    for rnds in [6, 10, 15, 20]:
        for sc in ["NONE", "S2_BLINDING"]:
            for mname, kw in p2_cfgs:
                for s in [42, 43]:
                    r = run_week11_fl(sd, f"p2_r{rnds}_{sc}_{mname}_s{s}", OUT_DIR, seed=s, num_rounds=rnds, scenario=sc, **kw)
                    r["method"] = mname
                    p2_rows.append(r)
    df_p2 = pd.DataFrame(p2_rows)
    df_p2.to_csv(METRICS_DIR / "phase2_convergence_raw.csv", index=False)
    print("=== PHASE 2 CONVERGENCE DONE ===", flush=True)

    # Phase 3: Non-IID Generalization (participation & Dirichlet skew)
    p3_rows = []
    for pr in [0.25, 0.50, 0.75, 1.00]:
        for s in [42, 43]:
            r = run_week11_fl(sd, f"p3_pr{pr}_s{s}", OUT_DIR, seed=s, num_rounds=10, num_clients=8, participation_rate=pr, dirichlet_alpha=0.5, scenario="S2_BLINDING")
            r["cond"] = f"part={pr}_K8_dir0.5"
            p3_rows.append(r)
    for da in [0.2, 0.5]:
        for s in [42, 43]:
            r = run_week11_fl(sd, f"p3_dir{da}_s{s}", OUT_DIR, seed=s, num_rounds=10, num_clients=5, participation_rate=1.0, dirichlet_alpha=da, scenario="S2_BLINDING")
            r["cond"] = f"dirichlet={da}_K5"
            p3_rows.append(r)
    pd.DataFrame(p3_rows).to_csv(METRICS_DIR / "phase3_noniid_gen_raw.csv", index=False)
    print("=== PHASE 3 NON-IID GENERALIZATION DONE ===", flush=True)

    # Phase 4: Adversarial Stress Testing
    p4_rows = []
    stress_specs = [
        ("ctrl_honest_0.0", "NONE", dict(malicious_frac=0.0)),
        ("S2_mal0.2", "S2_BLINDING", dict(malicious_frac=0.2)),
        ("S2_mal0.4", "S2_BLINDING", dict(malicious_frac=0.4)),
        ("S2_mal0.6", "S2_BLINDING", dict(malicious_frac=0.6)),
        ("ctrl_attack_1.0", "S2_BLINDING", dict(malicious_frac=1.0)),
        ("S2_extreme_15x", "S2_BLINDING", dict(malicious_frac=0.4, blinding_scale=15.0)),
        ("S2_multiclass_5", "S2_BLINDING", dict(malicious_frac=0.4, target_classes=[1, 2, 3, 4, 5])),
        ("S2_role_split_5", "S2_BLINDING", dict(malicious_frac=0.4, target_classes=[1, 2, 3, 4, 5], role_split=True)),
        ("S2_intermittent", "S2_BLINDING", dict(malicious_frac=0.4, intermittent=True)),
        ("S3_tf_w1", "S3_TF_REPUTATION", dict(malicious_frac=0.4, warm_rounds=1)),
        ("S6_combined_0.2", "S6_COMBINED", dict(malicious_frac=0.4, ref_mal_frac=0.2)),
        ("S7_poisonedfl", "S7_POISONEDFL", dict(malicious_frac=0.4)),
    ]
    for cname, sc, skw in stress_specs:
        for s in [42, 43]:
            r = run_week11_fl(sd, f"p4_{cname}_s{s}", OUT_DIR, seed=s, num_rounds=10, scenario=sc, **skw)
            r["stress_case"] = cname
            p4_rows.append(r)
    pd.DataFrame(p4_rows).to_csv(METRICS_DIR / "phase4_stress_raw.csv", index=False)
    print("=== PHASE 4 ADVERSARIAL STRESS DONE ===", flush=True)

    # Phase 5: Scalability (K = 5, 10, 15)
    p5_rows = []
    for k_cli in [5, 10, 15]:
        for mname, kw in p2_cfgs:
            r = run_week11_fl(sd, f"p5_K{k_cli}_{mname}", OUT_DIR, seed=42, num_rounds=6, num_clients=k_cli, scenario="S2_BLINDING", save_ckpt=True, **kw)
            r["method"] = mname
            p5_rows.append(r)
    pd.DataFrame(p5_rows).to_csv(METRICS_DIR / "phase5_scalability.csv", index=False)
    print("=== PHASE 5 SCALABILITY DONE ===", flush=True)


if __name__ == "__main__":
    main()
