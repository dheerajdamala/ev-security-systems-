"""Week 5 Unified Staged Experiment Runner (7 baselines, S1–S7, full Phase 6 metrics)."""

import argparse
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from attacks.simulator import AttackSimulator
from baselines.global_trust import GlobalReputationAggregator, aggregate_fltrust
from baselines.per_class_baselines import BaFFLeAggregator, aggregate_flshield, aggregate_lfighter
from data.veremi_pipeline import load_and_split_pipeline
from federated.fl_core import (
    aggregate_class_conditioned,
    aggregate_fedavg,
    evaluate_on_test,
    partition_rsus_dirichlet,
    train_local_rsu,
)
from models.ovr_model import OvRV2XModel, apply_delta
from physical_evidence.rsu_evidence import RSUPhysicalEvidenceManager
from trust.trust_framework import ClassConditionedTrustManager
from utils.reproducibility import RunLogger, load_and_validate_config, set_global_seed


def _comm_bytes(model: OvRV2XModel, num_clients: int) -> int:
    n_params = sum(p.numel() for p in model.parameters())
    return int(2 * num_clients * n_params * 4)  # float32 upload + broadcast


def run_experiment(config_path: str, log_dir: str, overrides: Dict = None) -> Dict:
    cfg = load_and_validate_config(config_path)
    if overrides:
        for sec, vals in overrides.items():
            cfg[sec].update(vals)

    exp = cfg["experiment"]
    set_global_seed(exp["seed"])

    split_data = load_and_split_pipeline(cfg)
    rsu_datasets = partition_rsus_dirichlet(split_data, exp["num_clients"], cfg["data"]["dirichlet_alpha"], exp["seed"])

    input_dim = len(split_data.feature_mean)
    global_model = OvRV2XModel(input_dim=input_dim, num_classes=exp["num_classes"])

    phys_mgr = RSUPhysicalEvidenceManager(cfg, exp["num_classes"], split_data.feature_mean, split_data.feature_std)
    a_cfg = cfg["attack"]
    inj_eps = a_cfg["evidence_manipulation"]["label_noise_eps"] if a_cfg["scenario"] in ("S5_LABEL_NOISE", "S6_COMBINED") else 0.0
    phys_mgr.build_initial_d_ref(split_data.dref_df, label_noise_eps=inj_eps, ref_malicious_fraction=a_cfg["ref_malicious_fraction"])

    # Corrected FLTrust root dataset (includes normal class 0 from dref_df, zero test leakage)
    from data.veremi_pipeline import FEATURE_COLS
    dref_x_norm = ((split_data.dref_df[FEATURE_COLS].to_numpy(dtype=np.float32) - split_data.feature_mean) / split_data.feature_std)
    dref_y_all = split_data.dref_df["attackType"].to_numpy(dtype=np.int64)
    # Cap class 0 to ~250 samples so root set is balanced and matches d_ref scale
    rng_root = np.random.default_rng(exp["seed"] + 777)
    root_idx = []
    for cls_id in range(0, exp["num_classes"] + 1):
        c_idx = np.where(dref_y_all == cls_id)[0]
        if len(c_idx) > 0:
            take = min(len(c_idx), 250)
            root_idx.extend(rng_root.choice(c_idx, size=take, replace=False).tolist())
    d_root_full = (dref_x_norm[root_idx], dref_y_all[root_idx])

    trust_mgr = ClassConditionedTrustManager(cfg, exp["num_clients"], exp["num_classes"])
    trust_mgr.init_best_checkpoint(global_model)

    global_rep_agg = GlobalReputationAggregator(exp["num_clients"], lam=cfg["trust"]["global_rep_lambda"])
    baffle_agg = BaFFLeAggregator(exp["num_classes"])
    attacker = AttackSimulator(cfg)
    logger = RunLogger(log_dir, cfg)

    rollback_triggered = False
    last_metrics: Dict = {}
    time_to_detection = None
    K = exp["num_clients"]

    for t in range(1, exp["num_rounds"] + 1):
        t_start = time.perf_counter()
        client_deltas = [
            train_local_rsu(global_model, rsu_datasets[i], exp["local_epochs"], exp["batch_size"], exp["lr"])
            for i in range(K)
        ]
        client_deltas = attacker.apply_attacks(t, client_deltas)
        refreshed = phys_mgr.refresh_evidence(split_data.dref_df, t, force=rollback_triggered, label_noise_eps=inj_eps)
        eps_estimates = {c: phys_mgr.estimate_evidence_noise(c, inj_eps) for c in range(1, exp["num_classes"] + 1)}

        t_agg_start = time.perf_counter()
        agg_mode = cfg["trust"]["aggregator"]
        client_weights = np.full(K, 1.0 / K)
        rollback_triggered = False

        if agg_mode == "fedavg":
            d_phi_agg, d_heads_agg = aggregate_fedavg(client_deltas)
            global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
        elif agg_mode == "global_rep":
            client_weights = global_rep_agg.step_weights(global_model, client_deltas, phys_mgr.d_ref)
            d_phi_agg, d_heads_agg = aggregate_fedavg(client_deltas, weights=client_weights)
            global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
        elif agg_mode == "fltrust":
            d_phi_agg, d_heads_agg = aggregate_fltrust(global_model, client_deltas, phys_mgr.d_ref, lr=exp["lr"], d_root_full=d_root_full)
            global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
        elif agg_mode == "flshield":
            d_phi_agg, d_heads_agg, client_weights = aggregate_flshield(global_model, client_deltas, phys_mgr.d_ref)
            global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
        elif agg_mode == "baffle":
            d_phi_agg, d_heads_agg, rejected = baffle_agg.validate_and_aggregate(global_model, client_deltas, phys_mgr.d_ref)
            if not rejected:
                global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
            else:
                rollback_triggered = True
        elif agg_mode == "lfighter":
            d_phi_agg, d_heads_agg, client_weights = aggregate_lfighter(client_deltas)
            global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
        elif agg_mode == "class_conditioned":
            alpha, diag = trust_mgr.evaluate_and_estimate_trust(global_model, client_deltas, phys_mgr.d_ref, eps_estimates)
            # Average effective weight across target/all classes for security telemetry
            client_weights = alpha.mean(axis=1)
            tf_events = trust_mgr.detect_trust_farming(t, diag)
            for ev in tf_events:
                logger.log_event(ev)
                if time_to_detection is None:
                    time_to_detection = t

            d_phi_agg, d_heads_agg = aggregate_class_conditioned(
                client_deltas, alpha, cfg["trust"]["norm_clip_tau"], cfg["trust"]["backbone_agg"]
            )
            cand_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
            global_model, rollback_triggered, r_cand, r_best = trust_mgr.anchored_checkpoint_rollback(
                cand_model, phys_mgr.d_ref, diag
            )
            if rollback_triggered:
                logger.log_event({"round": t, "type": "ROLLBACK_TRIGGERED", "r_cand": r_cand, "r_best": r_best})
                if time_to_detection is None:
                    time_to_detection = t
        else:
            raise ValueError(f"Unknown aggregator: {agg_mode}")

        agg_time_s = time.perf_counter() - t_agg_start
        round_time_s = time.perf_counter() - t_start

        builders, spenders = attacker.get_role_split(t)
        honest_ids = [i for i in range(K) if i not in attacker.malicious_ids]
        mal_accept_rate = float(np.sum(client_weights[spenders])) if spenders else 0.0
        honest_accept_rate = float(np.sum(client_weights[honest_ids])) if honest_ids else 0.0
        if agg_mode == "class_conditioned" and spenders:
            target_head_mal_w = float(max(np.sum(alpha[spenders, c - 1]) for c in attacker.target_classes))
        else:
            target_head_mal_w = mal_accept_rate
        if spenders and mal_accept_rate < 0.05 and time_to_detection is None:
            time_to_detection = t

        ideal_w = np.zeros(K, dtype=np.float64)
        if honest_ids:
            ideal_w[honest_ids] = 1.0 / len(honest_ids)
        trust_err = float(np.sum(np.abs(client_weights - ideal_w)))

        last_metrics = evaluate_on_test(global_model, split_data)
        target_recalls = [last_metrics["per_class_recall"][c] for c in attacker.target_classes if c in last_metrics["per_class_recall"]]
        asr = 1.0 - float(min(target_recalls)) if target_recalls else 0.0

        logger.log_round({
            "round": t,
            "aggregator": agg_mode,
            "scenario": a_cfg["scenario"],
            "refreshed": refreshed,
            "rollback": rollback_triggered,
            "builders": builders,
            "spenders": spenders,
            "malicious_acceptance_rate": mal_accept_rate,
            "target_head_malicious_weight": target_head_mal_w,
            "honest_acceptance_rate": honest_accept_rate,
            "trust_estimation_error": trust_err,
            "attack_success_rate": asr,
            "time_to_detection": time_to_detection,
            "round_time_s": round_time_s,
            "agg_time_s": agg_time_s,
            "comm_bytes": _comm_bytes(global_model, K),
            "phys_fpr": getattr(phys_mgr, "last_phys_fpr", 0.0),
            "phys_fnr": getattr(phys_mgr, "last_phys_fnr", 0.0),
            "dref_support_per_class": {c: len(phys_mgr.d_ref[c][0]) for c in phys_mgr.d_ref},
            **last_metrics,
        })

    ckpt_dir = Path(log_dir).parents[1] / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(global_model.state_dict(), ckpt_dir / f"{exp['name']}_{cfg['trust']['aggregator']}_{a_cfg['scenario']}_s{exp['seed']}.pt")
    return last_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()
    res = run_experiment(args.config, args.log_dir)
    print("Run completed:", res["overall_acc"], res["macro_f1"], res["worst_class_recall"])
