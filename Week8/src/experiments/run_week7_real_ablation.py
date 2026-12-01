"""Phase 7: Ablation & Sensitivity on real VeReMi-Extension (3 seeds per setting)."""

import json
import os
from pathlib import Path

import pandas as pd

from experiments.run_fl import run_experiment


os.environ["LOKY_MAX_CPU_COUNT"] = "4"
SUB_CSV = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
CFG_PATH = r"E:\final\Week7\configs\week7_real_veremi.yaml"
OUT_ROOT = Path(r"E:\final\Week7\outputs\logs\real_ablation")
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def main():
    ablations = [
        ("tau_conf_0.0", "S2_BLINDING", {"trust_mode": "confidence_calibrated", "tau_conf": 0.0}, {}),
        ("tau_conf_0.1", "S2_BLINDING", {"trust_mode": "confidence_calibrated", "tau_conf": 0.1}, {}),
        ("tau_conf_0.5", "S2_BLINDING", {"trust_mode": "confidence_calibrated", "tau_conf": 0.5}, {}),
        ("quorum_q1", "S6_COMBINED", {"trust_mode": "confidence_calibrated", "tau_conf": 0.1}, {"quorum_q": 1}),
        ("quorum_q2", "S6_COMBINED", {"trust_mode": "confidence_calibrated", "tau_conf": 0.1}, {"quorum_q": 2}),
        ("refresh_W2", "S3_TF_REPUTATION", {"trust_mode": "confidence_calibrated", "tau_conf": 0.1}, {"refresh_period_W": 2}),
        ("refresh_W999", "S3_TF_REPUTATION", {"trust_mode": "confidence_calibrated", "tau_conf": 0.1}, {"refresh_period_W": 999}),
    ]
    rows = []
    for label, sc, t_ov, p_ov in ablations:
        for seed in [42, 43, 44]:
            log_dir = OUT_ROOT / f"{label}_s{seed}"
            ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
            res = run_experiment(
                CFG_PATH, str(log_dir),
                overrides={
                    "experiment": {"seed": seed, "num_rounds": 8},
                    "data": {"veremi_path": SUB_CSV},
                    "trust": {"aggregator": "class_conditioned", "backbone_agg": "coord_median", **t_ov},
                    "physical_evidence": p_ov,
                    "attack": {"scenario": sc, "ref_malicious_fraction": ref_mal},
                },
            )
            last = json.loads((log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            rows.append({
                "ablation": label, "scenario": sc, "seed": seed,
                "acc": res["overall_acc"], "f1": res["macro_f1"],
                "hon": last["honest_acceptance_rate"], "mal": last["malicious_acceptance_rate"],
                "tgt_mal": last["target_head_malicious_weight"],
            })
    df = pd.DataFrame(rows)
    sum_df = df.groupby(["ablation", "scenario"]).mean(numeric_only=True).drop(columns=["seed"]).reset_index()
    sum_df.to_csv(r"E:\final\Week7\outputs\metrics\real_veremi_ablation.csv", index=False)
    print(sum_df.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

