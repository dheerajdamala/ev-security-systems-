"""Phase 1 & 2 Forensic Audit Script on Frozen Week 5 Artifacts."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from data.veremi_pipeline import load_and_split_pipeline
from federated.fl_core import partition_rsus_dirichlet, train_local_rsu
from models.ovr_model import OvRV2XModel
from physical_evidence.rsu_evidence import RSUPhysicalEvidenceManager
from trust.trust_framework import ClassConditionedTrustManager
from utils.reproducibility import load_and_validate_config, set_global_seed


def main():
    raw = pd.read_csv(r"E:\final\Week5\outputs\logs\stage_c\stage_c_raw_results.csv")
    print(f"Total Stage C rows: {len(raw)}")
    cc = raw[raw["baseline"] == "class_conditioned"]
    print("\n=== Week 5 class_conditioned per-seed ===")
    print(cc[["scenario", "seed", "overall_acc", "macro_f1", "worst_class_recall", "malicious_acceptance_rate", "trust_estimation_error"]].to_string(index=False))

    # Recalculate mean/std independently
    grp = raw.groupby(["scenario", "baseline"]).agg(
        acc_mean=("overall_acc", "mean"),
        acc_std=("overall_acc", "std"),
        mal_acc_mean=("malicious_acceptance_rate", "mean"),
    ).reset_index()
    print("\n=== Recalculated NONE vs S2 vs S3 vs S6 (class_conditioned) ===")
    print(grp[grp["baseline"] == "class_conditioned"].to_string(index=False))

    # Round-by-round inspection for NONE_class_conditioned_s42, s43, s44
    for s in [42, 43, 44]:
        p = Path(rf"E:\final\Week5\outputs\logs\stage_c\NONE_class_conditioned_s{s}\metrics.jsonl")
        print(f"\n=== NONE_class_conditioned_s{s} ===")
        for line in p.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            print(f"  R{d['round']}: acc={d['overall_acc']:.4f}, f1={d['macro_f1']:.4f}, worst={d['worst_class_recall']:.4f}, rb={d['rollback']}")

    # Inspect exact per-client s_ic, eta_c, s_hat, and alpha in Round 1 & Round 2 of NONE s42
    cfg = load_and_validate_config(r"E:\final\Week5\configs\week5_main.yaml")
    set_global_seed(42)
    sd = load_and_split_pipeline(cfg)
    rsu_ds = partition_rsus_dirichlet(sd, 10, cfg["data"]["dirichlet_alpha"], 42)
    model = OvRV2XModel(len(sd.feature_mean), 5)
    phys = RSUPhysicalEvidenceManager(cfg, 5, sd.feature_mean, sd.feature_std)
    phys.build_initial_d_ref(sd.dref_df)
    tmgr = ClassConditionedTrustManager(cfg, 10, 5)
    tmgr.init_best_checkpoint(model)
    deltas = [train_local_rsu(model, rsu_ds[i], 2, 64, 0.005) for i in range(10)]
    alpha, diag = tmgr.evaluate_and_estimate_trust(model, deltas, phys.d_ref, {c: 0.02 for c in range(1, 6)})
    print("\n=== Round 1 Diagnostics (NONE s42) ===")
    for c in range(1, 6):
        d = diag[c]
        s_raw = [round(v + d["eta_c"], 3) for v in d["s_hat"]]
        print(f"  Class {c}: n_c={d['n_c']}, eta_c={d['eta_c']:.3f}, r_curr={d['r_curr']:.3f}, ret={d['retention_mode']}, active={d['active_clients']}, alpha_sum={alpha[:,c-1].sum():.2f}, raw_s={s_raw}")


if __name__ == "__main__":
    main()

