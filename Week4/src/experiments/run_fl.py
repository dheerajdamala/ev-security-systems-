"""End-to-end federated execution script for Week 4 integration & smoke tests."""

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from attacks.simulator import AttackSimulator
from baselines.global_trust import GlobalReputationAggregator, aggregate_fltrust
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


def run_experiment(config_path: str, log_dir: str) -> Dict:
    cfg = load_and_validate_config(config_path)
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

    trust_mgr = ClassConditionedTrustManager(cfg, exp["num_clients"], exp["num_classes"])
    trust_mgr.init_best_checkpoint(global_model)

    global_rep_agg = GlobalReputationAggregator(exp["num_clients"], lam=cfg["trust"]["global_rep_lambda"])
    attacker = AttackSimulator(cfg)
    logger = RunLogger(log_dir, cfg)

    rollback_triggered = False
    last_metrics = {}

    for t in range(1, exp["num_rounds"] + 1):
        # Local RSU training
        client_deltas = [
            train_local_rsu(global_model, rsu_datasets[i], exp["local_epochs"], exp["batch_size"], exp["lr"])
            for i in range(exp["num_clients"])
        ]
        # Apply configured attack S1..S7
        client_deltas = attacker.apply_attacks(t, client_deltas)

        # Evidence refresh
        refreshed = phys_mgr.refresh_evidence(split_data.dref_df, t, force=rollback_triggered, label_noise_eps=inj_eps)
        eps_estimates = {c: phys_mgr.estimate_evidence_noise(c, inj_eps) for c in range(1, exp["num_classes"] + 1)}

        agg_mode = cfg["trust"]["aggregator"]
        if agg_mode == "fedavg":
            d_phi_agg, d_heads_agg = aggregate_fedavg(client_deltas)
            global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
            rollback_triggered = False
            diag = {}
        elif agg_mode == "global_rep":
            w = global_rep_agg.step_weights(global_model, client_deltas, phys_mgr.d_ref)
            d_phi_agg, d_heads_agg = aggregate_fedavg(client_deltas, weights=w)
            global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
            rollback_triggered = False
            diag = {}
        elif agg_mode == "fltrust":
            d_phi_agg, d_heads_agg = aggregate_fltrust(global_model, client_deltas, phys_mgr.d_ref, lr=exp["lr"])
            global_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
            rollback_triggered = False
            diag = {}
            alpha_col_sums = []
        else:
            alpha, diag = trust_mgr.evaluate_and_estimate_trust(global_model, client_deltas, phys_mgr.d_ref, eps_estimates)
            alpha_col_sums = alpha.sum(axis=0).tolist()
            tf_events = trust_mgr.detect_trust_farming(t, diag)
            for ev in tf_events:
                logger.log_event(ev)

            d_phi_agg, d_heads_agg = aggregate_class_conditioned(
                client_deltas, alpha, cfg["trust"]["norm_clip_tau"], cfg["trust"]["backbone_agg"]
            )
            cand_model = apply_delta(global_model, d_phi_agg, d_heads_agg)
            global_model, rollback_triggered, r_cand, r_best = trust_mgr.anchored_checkpoint_rollback(
                cand_model, phys_mgr.d_ref, diag
            )
            if rollback_triggered:
                logger.log_event({"round": t, "type": "ROLLBACK_TRIGGERED", "r_cand": r_cand, "r_best": r_best})

        builders, spenders = attacker.get_role_split(t)
        last_metrics = evaluate_on_test(global_model, split_data)
        logger.log_round({
            "round": t,
            "aggregator": agg_mode,
            "scenario": a_cfg["scenario"],
            "refreshed": refreshed,
            "rollback": rollback_triggered,
            "malicious_ids": attacker.malicious_ids,
            "builders": builders,
            "spenders": spenders,
            "alpha_col_sums": alpha_col_sums if agg_mode == "class_conditioned" else [],
            **last_metrics,
        })

    ckpt_dir = Path(log_dir).parents[1] / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(global_model.state_dict(), ckpt_dir / f"{exp['name']}_final.pt")
    return last_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--log-dir", required=True)
    args = parser.parse_args()
    res = run_experiment(args.config, args.log_dir)
    print("Run completed:", res)

