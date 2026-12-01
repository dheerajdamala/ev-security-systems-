"""Phase 6 Pilot: Compare Original, Candidates A/B/C, and Corrected FLTrust."""

import json
import os
from pathlib import Path

import pandas as pd

from experiments.run_fl import run_experiment


os.environ["LOKY_MAX_CPU_COUNT"] = "4"
CFG_PATH = r"E:\final\Week6\configs\week5_main.yaml"
OUT_ROOT = Path(r"E:\final\Week6\outputs\logs\pilot")
OUT_ROOT.mkdir(parents=True, exist_ok=True)


def main():
    variants = [
        ("original", {"trust": {"aggregator": "class_conditioned", "trust_mode": "original", "backbone_agg": "uniform_clipped"}}),
        ("candidate_a", {"trust": {"aggregator": "class_conditioned", "trust_mode": "candidate_a", "backbone_agg": "coord_median"}}),
        ("candidate_b", {"trust": {"aggregator": "class_conditioned", "trust_mode": "candidate_b", "backbone_agg": "coord_median"}}),
        ("candidate_c", {"trust": {"aggregator": "class_conditioned", "trust_mode": "candidate_c", "backbone_agg": "coord_median"}}),
        ("fltrust_corrected", {"trust": {"aggregator": "fltrust"}}),
    ]
    scenarios = ["NONE", "S2_BLINDING", "S3_TF_REPUTATION", "S6_COMBINED"]
    rows = []
    for sc in scenarios:
        for name, ov in variants:
            log_dir = OUT_ROOT / f"{sc}_{name}"
            ref_mal = 0.2 if sc == "S6_COMBINED" else 0.0
            merged_ov = {
                "experiment": {"seed": 42, "num_rounds": 8},
                "trust": ov["trust"],
                "attack": {"scenario": sc, "ref_malicious_fraction": ref_mal},
            }
            res = run_experiment(CFG_PATH, str(log_dir), overrides=merged_ov)
            last = json.loads((log_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            rows.append({
                "scenario": sc,
                "variant": name,
                "acc": round(res["overall_acc"], 4),
                "f1": round(res["macro_f1"], 4),
                "worst_rec": round(res["worst_class_recall"], 4),
                "hon_acc": round(last["honest_acceptance_rate"], 4),
                "mal_acc": round(last["malicious_acceptance_rate"], 4),
                "tgt_mal_w": round(last["target_head_malicious_weight"], 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(r"E:\final\Week6\outputs\metrics\pilot_comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()

