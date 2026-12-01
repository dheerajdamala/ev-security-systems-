"""Stage B/C Controlled Comparative Experiment Runner (7 baselines x 5 scenarios x 3 seeds)."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.run_fl import run_experiment


os.environ["LOKY_MAX_CPU_COUNT"] = "4"
CFG_PATH = r"E:\final\Week5\configs\week5_main.yaml"
OUT_ROOT = Path(r"E:\final\Week5\outputs\logs\stage_c")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

BASELINES = ["fedavg", "fltrust", "flshield", "baffle", "global_rep", "lfighter", "class_conditioned"]
SCENARIOS = ["NONE", "S2_BLINDING", "S3_TF_REPUTATION", "S6_COMBINED", "S7_POISONEDFL"]
SEEDS = [42, 43, 44]


def main():
    rows = []
    for sc in SCENARIOS:
        for b in BASELINES:
            for seed in SEEDS:
                log_dir = OUT_ROOT / f"{sc}_{b}_s{seed}"
                ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
                res = run_experiment(
                    CFG_PATH,
                    str(log_dir),
                    overrides={
                        "experiment": {"seed": seed, "num_rounds": 8},
                        "trust": {"aggregator": b},
                        "attack": {"scenario": sc, "ref_malicious_fraction": ref_mal},
                    },
                )
                # Read final round telemetry from metrics.jsonl
                last_rec = json.loads((log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
                rows.append({
                    "scenario": sc,
                    "baseline": b,
                    "seed": seed,
                    "overall_acc": res["overall_acc"],
                    "macro_f1": res["macro_f1"],
                    "weighted_f1": res["weighted_f1"],
                    "worst_class_recall": res["worst_class_recall"],
                    "attack_success_rate": last_rec["attack_success_rate"],
                    "malicious_acceptance_rate": last_rec["malicious_acceptance_rate"],
                    "trust_estimation_error": last_rec["trust_estimation_error"],
                    "agg_time_s": last_rec["agg_time_s"],
                    "comm_bytes": last_rec["comm_bytes"],
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_ROOT / "stage_c_raw_results.csv", index=False)

    summary = df.groupby(["scenario", "baseline"]).agg(
        acc_mean=("overall_acc", "mean"),
        acc_std=("overall_acc", "std"),
        f1_mean=("macro_f1", "mean"),
        f1_std=("macro_f1", "std"),
        worst_rec_mean=("worst_class_recall", "mean"),
        worst_rec_std=("worst_class_recall", "std"),
        asr_mean=("attack_success_rate", "mean"),
        mal_acc_mean=("malicious_acceptance_rate", "mean"),
        trust_err_mean=("trust_estimation_error", "mean"),
        agg_ms_mean=("agg_time_s", lambda s: 1000.0 * s.mean()),
    ).reset_index()
    summary.to_csv(OUT_ROOT / "stage_c_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

