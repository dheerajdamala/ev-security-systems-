"""Phase 3 & 4 Validation: Dataset Snapshot, 7 Baselines Stage A, and S1–S7 Attack Verification."""

import json
from pathlib import Path

import numpy as np
import torch

from attacks.simulator import AttackSimulator
from data.veremi_pipeline import assert_no_leakage, load_and_split_pipeline
from experiments.run_fl import run_experiment
from models.ovr_model import OvRV2XModel, get_decomposed_state
from physical_evidence.rsu_evidence import RSUPhysicalEvidenceManager
from utils.reproducibility import load_and_validate_config, set_global_seed


CFG_PATH = r"E:\final\Week5\configs\week5_main.yaml"
OUT_DIR = Path(r"E:\final\Week5\outputs\logs\validation")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def validate_dataset_snapshot():
    cfg = load_and_validate_config(CFG_PATH)
    sd = load_and_split_pipeline(cfg)
    assert_no_leakage(sd.train_df, sd.dref_df, sd.test_df)
    phys = RSUPhysicalEvidenceManager(cfg, cfg["experiment"]["num_classes"], sd.feature_mean, sd.feature_std)
    d_ref = phys.build_initial_d_ref(sd.dref_df)
    summary = {
        "provenance": sd.train_df["provenance"].iloc[0],
        "stats": sd.stats,
        "nans": int(sd.train_df.isna().sum().sum() + sd.dref_df.isna().sum().sum() + sd.test_df.isna().sum().sum()),
        "phys_fpr": phys.last_phys_fpr,
        "phys_fnr": phys.last_phys_fnr,
        "dref_support": {int(c): int(len(d_ref[c][0])) for c in d_ref},
    }
    (OUT_DIR / "dataset_snapshot.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DATASET_SNAPSHOT:", summary["stats"], "phys_fpr:", summary["phys_fpr"], "phys_fnr:", summary["phys_fnr"])


def validate_attacks_s1_to_s7():
    cfg = load_and_validate_config(CFG_PATH)
    model = OvRV2XModel(input_dim=12, num_classes=cfg["experiment"]["num_classes"])
    phi, heads = get_decomposed_state(model)
    base_deltas = [
        ({k: torch.ones_like(v) * 0.1 for k, v in phi.items()},
         {c: {k: torch.ones_like(v) * 0.1 for k, v in heads[c].items()} for c in heads})
        for _ in range(cfg["experiment"]["num_clients"])
    ]
    scenarios = ["S1_SINGLE", "S2_BLINDING", "S3_TF_REPUTATION", "S4_TF_SUPPORT", "S5_LABEL_NOISE", "S6_COMBINED", "S7_POISONEDFL"]
    results = {}
    for sc in scenarios:
        c_copy = load_and_validate_config(CFG_PATH)
        c_copy["attack"]["scenario"] = sc
        set_global_seed(42)
        sim = AttackSimulator(c_copy)
        out_r4 = sim.apply_attacks(4, base_deltas)
        b_r4, s_r4 = sim.get_role_split(4)
        b_r5, s_r5 = sim.get_role_split(5)
        changed = sum(
            1 for i in range(len(base_deltas))
            if not all(torch.allclose(out_r4[i][1][c]["weight"], base_deltas[i][1][c]["weight"]) for c in heads)
        )
        results[sc] = {
            "malicious_ids": sim.malicious_ids,
            "r4_builders": b_r4,
            "r4_spenders": s_r4,
            "r5_builders": b_r5,
            "r5_spenders": s_r5,
            "clients_with_modified_head_deltas_r4": changed,
        }
    (OUT_DIR / "attack_validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("ATTACK_VALIDATION:", {k: (v["clients_with_modified_head_deltas_r4"], v["r4_spenders"], v["r5_spenders"]) for k, v in results.items()})


def run_stage_a_functional():
    baselines = ["fedavg", "fltrust", "flshield", "baffle", "global_rep", "lfighter", "class_conditioned"]
    stage_a = {}
    for b in baselines:
        res = run_experiment(
            CFG_PATH,
            str(OUT_DIR / f"stage_a_{b}"),
            overrides={"experiment": {"num_rounds": 2}, "trust": {"aggregator": b}},
        )
        stage_a[b] = {"acc": res["overall_acc"], "macro_f1": res["macro_f1"], "worst_recall": res["worst_class_recall"]}
        print(f"STAGE_A [{b}]: acc={res['overall_acc']:.4f}, f1={res['macro_f1']:.4f}, worst={res['worst_class_recall']:.4f}")
    (OUT_DIR / "stage_a_summary.json").write_text(json.dumps(stage_a, indent=2), encoding="utf-8")


if __name__ == "__main__":
    validate_dataset_snapshot()
    validate_attacks_s1_to_s7()
    run_stage_a_functional()

