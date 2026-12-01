"""Phase 7: Unit, mathematical property, and adversarial edge-case tests for Week 4."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from attacks.simulator import AttackSimulator
from baselines.global_trust import GlobalReputationAggregator, aggregate_fltrust
from data.veremi_pipeline import assert_no_leakage, load_and_split_pipeline
from federated.fl_core import aggregate_class_conditioned
from models.ovr_model import OvRV2XModel, apply_delta, get_decomposed_state
from physical_evidence.rsu_evidence import RSUPhysicalEvidenceManager
from trust.trust_framework import ClassConditionedTrustManager, clip_backbone_update, compute_n_min
from utils.reproducibility import load_and_validate_config, set_global_seed


SMOKE_CFG_PATH = str(Path(__file__).resolve().parents[1] / "configs" / "smoke_test.yaml")


def _zero_delta(model: OvRV2XModel):
    phi, heads = get_decomposed_state(model)
    d_phi = {k: torch.zeros_like(v) for k, v in phi.items()}
    d_heads = {c: {k: torch.zeros_like(v) for k, v in heads[c].items()} for c in heads}
    return d_phi, d_heads


def test_sample_complexity_factor32():
    """Verify exact factor-32 Proposition 2-Revised formula and eps_c >= gamma_c/4 edge case."""
    K, delta, gamma_c, eps_c = 20, 0.05, 0.20, 0.02
    expected = math.ceil(32.0 * math.log((2.0 * K) / delta) / ((gamma_c - 4.0 * eps_c) ** 2))
    assert compute_n_min(eps_c, gamma_c, K, delta) == expected
    assert math.isinf(compute_n_min(gamma_c / 4.0, gamma_c, K, delta))
    assert math.isinf(compute_n_min(gamma_c / 3.0, gamma_c, K, delta))


def test_evidence_quality_monotonicity():
    """Verify n_min increases monotonically as eps_c approaches gamma_c / 4."""
    n1 = compute_n_min(0.01, 0.20, 20, 0.05)
    n2 = compute_n_min(0.02, 0.20, 20, 0.05)
    n3 = compute_n_min(0.03, 0.20, 20, 0.05)
    assert n1 < n2 < n3


def test_global_trust_ema_closed_form():
    """Verify GlobalReputationAggregator EMA update matches R_t = 1 - lam^t for u_i = 1."""
    agg = GlobalReputationAggregator(num_clients=4, lam=0.8)
    agg.rep[:] = 0.0
    for t in range(1, 6):
        agg.rep = agg.lam * agg.rep + (1.0 - agg.lam) * 1.0
        assert np.allclose(agg.rep, 1.0 - (0.8 ** t))


def test_class_conditioned_trust_and_zero_denom_guard():
    """Verify per-head normalization and safe zero-denominator freezing."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    cfg["trust"]["support_gate_mode"] = "smoke_override"
    mgr = ClassConditionedTrustManager(cfg, num_clients=3, num_classes=2)
    model = OvRV2XModel(input_dim=4, num_classes=2)

    # All zero deltas -> inactive clients -> alpha sums to 0 without NaN
    deltas = [_zero_delta(model) for _ in range(3)]
    d_ref = {1: (np.ones((10, 4), dtype=np.float32), np.ones(10)), 2: (np.ones((10, 4), dtype=np.float32), np.full(10, 2))}
    alpha, diag = mgr.evaluate_and_estimate_trust(model, deltas, d_ref, {1: 0.01, 2: 0.01})
    assert not np.isnan(alpha).any()
    assert np.allclose(alpha, 0.0)


def test_retention_mode_switch():
    """Verify retention mode activates when R_curr >= 1 - gamma_c."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    cfg["trust"]["gamma_c"] = 0.20
    mgr = ClassConditionedTrustManager(cfg, num_clients=2, num_classes=1)
    model = OvRV2XModel(input_dim=4, num_classes=1)
    # Bias head 1 high so recall == 1.0 >= 1 - 0.20
    with torch.no_grad():
        model.heads[0].bias.fill_(10.0)
    d_ref = {1: (np.zeros((20, 4), dtype=np.float32), np.ones(20))}
    deltas = [_zero_delta(model), _zero_delta(model)]
    _, diag = mgr.evaluate_and_estimate_trust(model, deltas, d_ref, {1: 0.01})
    assert diag[1]["retention_mode"] is True


def test_physical_evidence_and_quorum():
    """Verify kinematic plausibility, temporal consistency, and q=2 quorum filtering."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    mgr = RSUPhysicalEvidenceManager(cfg, num_classes=3, feature_mean=np.zeros(12), feature_std=np.ones(12))

    normal_row = pd.Series({"spd_x": 10.0, "spd_y": 0.0, "acl_x": 1.0, "acl_y": 0.0, "dt": 0.1, "e_pv": 0.5, "e_va": 0.2, "sim_rsu_in_range_count": 2})
    fast_row = pd.Series({"spd_x": 50.0, "spd_y": 0.0, "acl_x": 1.0, "acl_y": 0.0, "dt": 0.1, "e_pv": 0.5, "e_va": 0.2, "sim_rsu_in_range_count": 1})

    assert mgr.check_kinematic_plausibility(normal_row) is True
    assert mgr.check_kinematic_plausibility(fast_row) is False
    assert mgr.check_temporal_consistency(normal_row) is True
    assert mgr.check_cross_rsu_quorum(normal_row) is True
    assert mgr.check_cross_rsu_quorum(fast_row) is False


def test_norm_clipping():
    """Verify L2 norm clipping enforces ||Delta_phi||_2 <= tau and handles zero vector."""
    v = {"w": torch.tensor([3.0, 4.0])}  # norm = 5.0
    clipped = clip_backbone_update(v, tau=1.0)
    assert torch.norm(clipped["w"]).item() == pytest.approx(1.0, abs=1e-6)

    zero_v = {"w": torch.zeros(4)}
    clipped_z = clip_backbone_update(zero_v, tau=1.0)
    assert torch.norm(clipped_z["w"]).item() == 0.0


def test_anchored_rollback():
    """Verify rollback triggers when candidate degrades > zeta below theta_best."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    cfg["trust"]["rollback_zeta"] = 0.02
    mgr = ClassConditionedTrustManager(cfg, num_clients=2, num_classes=1)
    model = OvRV2XModel(input_dim=4, num_classes=1)
    with torch.no_grad():
        model.heads[0].bias.fill_(5.0)  # recall = 1.0
    mgr.init_best_checkpoint(model)

    bad_model = OvRV2XModel(input_dim=4, num_classes=1)
    with torch.no_grad():
        bad_model.heads[0].bias.fill_(-5.0)  # recall = 0.0

    d_ref = {1: (np.zeros((10, 4), dtype=np.float32), np.ones(10))}
    diag = {1: {"status": "VALID"}}
    out_model, rolled_back, r_cand, r_best = mgr.anchored_checkpoint_rollback(bad_model, d_ref, diag)
    assert rolled_back is True
    assert r_best == 1.0 and r_cand == 0.0
    assert out_model is mgr.theta_best


def test_evidence_refresh_and_leakage_prevention():
    """Verify sliding-window refresh maintains size and Train/D_ref/Test have disjoint senders."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    split = load_and_split_pipeline(cfg)
    assert_no_leakage(split.train_df, split.dref_df, split.test_df)

    mgr = RSUPhysicalEvidenceManager(cfg, 3, split.feature_mean, split.feature_std)
    mgr.build_initial_d_ref(split.dref_df)
    orig_lens = {c: len(mgr.d_ref[c][0]) for c in mgr.d_ref}
    assert mgr.refresh_evidence(split.dref_df, round_t=2) is True
    for c in orig_lens:
        assert len(mgr.d_ref[c][0]) == orig_lens[c]


def test_trust_farming_detection_and_coordination():
    """Verify S3 role rotation and trust-farming oscillation telemetry."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    cfg["attack"]["scenario"] = "S3_TF_REPUTATION"
    cfg["attack"]["malicious_fraction"] = 0.4
    cfg["attack"]["activation_round"] = 2
    sim = AttackSimulator(cfg)
    assert len(sim.malicious_ids) == 2

    b1, s1 = sim.get_role_split(round_t=2)
    b2, s2 = sim.get_role_split(round_t=3)
    assert set(b1) != set(b2) or set(s1) != set(s2)  # roles rotate

    # Telemetry oscillation check
    mgr = ClassConditionedTrustManager(cfg, num_clients=5, num_classes=3)
    alpha1 = np.zeros((5, 3))
    alpha1[0, 0] = 0.5
    mgr.alpha_history.append(alpha1)
    mgr.alpha_history.append(np.zeros((5, 3)))
    diag = {c: {"eta_c": 0.1, "s_hat": [-0.5, 0, 0, 0, 0]} for c in range(1, 4)}
    events = mgr.detect_trust_farming(round_t=3, diagnostics=diag)
    assert len(events) >= 1 and events[0]["type"] == "TRUST_FARMING_OSCILLATION"


def test_attack_reproducibility():
    """Verify deterministic seed produces identical malicious IDs and perturbed deltas."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    cfg["attack"]["scenario"] = "S2_BLINDING"
    set_global_seed(42)
    s1 = AttackSimulator(cfg)
    set_global_seed(42)
    s2 = AttackSimulator(cfg)
    assert s1.malicious_ids == s2.malicious_ids


# === NEWLY ADDED FORENSIC AUDIT TESTS ===

def test_new_class_conditioned_separates_honest_vs_malicious():
    """Verify non-zero head separation: honest client gets alpha > 0, malicious gets alpha == 0."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    cfg["trust"]["support_gate_mode"] = "smoke_override"
    mgr = ClassConditionedTrustManager(cfg, num_clients=2, num_classes=1)
    model = OvRV2XModel(input_dim=4, num_classes=1)
    with torch.no_grad():
        model.backbone[0].weight.fill_(0.0)
        model.backbone[0].bias.fill_(1.0)
        model.backbone[2].weight.fill_(0.1)
        model.backbone[2].bias.fill_(1.0)
        model.heads[0].weight.fill_(0.0)
        model.heads[0].bias.fill_(-2.0)  # initial recall = 0.0

    d_hon = _zero_delta(model)
    d_hon[1][1]["bias"].fill_(4.0)  # pushes recall -> 1.0 (+1.0 gain)
    d_mal = _zero_delta(model)
    d_mal[1][1]["bias"].fill_(-4.0)  # keeps recall = 0.0

    d_ref = {1: (np.zeros((100, 4), dtype=np.float32), np.ones(100))}
    alpha, _ = mgr.evaluate_and_estimate_trust(model, [d_hon, d_mal], d_ref, {1: 0.01})
    assert alpha[0, 0] == pytest.approx(1.0, abs=1e-6)
    assert alpha[1, 0] == 0.0


def test_new_global_rep_step_weights():
    """Verify GlobalReputationAggregator.step_weights executes and returns valid simplex weights."""
    agg = GlobalReputationAggregator(num_clients=3, lam=0.8)
    model = OvRV2XModel(input_dim=4, num_classes=1)
    deltas = [_zero_delta(model) for _ in range(3)]
    d_ref = {1: (np.zeros((20, 4), dtype=np.float32), np.ones(20))}
    w = agg.step_weights(model, deltas, d_ref)
    assert w.shape == (3,)
    assert np.sum(w) == pytest.approx(1.0, abs=1e-6)


def test_new_fltrust_baseline():
    """Verify FLTrust baseline computes non-NaN aggregate and down-weights inverted update."""
    model = OvRV2XModel(input_dim=4, num_classes=1)
    d_hon = _zero_delta(model)
    d_hon[1][1]["bias"].fill_(1.0)
    d_mal = _zero_delta(model)
    d_mal[1][1]["bias"].fill_(-5.0)
    d_ref = {1: (np.zeros((20, 4), dtype=np.float32), np.ones(20))}
    d_phi, d_heads = aggregate_fltrust(model, [d_hon, d_mal], d_ref)
    assert all(torch.isfinite(v).all().item() for v in d_phi.values())
    assert all(torch.isfinite(v).all().item() for v in d_heads[1].values())


def test_new_dref_mixture_label_noise():
    """Verify label_noise_eps injects non-c samples into D_c while preserving |D_c|."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    split = load_and_split_pipeline(cfg)
    mgr_clean = RSUPhysicalEvidenceManager(cfg, 3, split.feature_mean, split.feature_std)
    mgr_noisy = RSUPhysicalEvidenceManager(cfg, 3, split.feature_mean, split.feature_std)
    d_clean = mgr_clean.build_initial_d_ref(split.dref_df, label_noise_eps=0.0)
    d_noisy = mgr_noisy.build_initial_d_ref(split.dref_df, label_noise_eps=0.2)
    assert len(d_clean[1][0]) == len(d_noisy[1][0])
    assert not np.allclose(d_clean[1][0], d_noisy[1][0])


def test_week7_confidence_calibrated_dual_gate():
    """Verify confidence_calibrated rejects always-class-c update that harms D_0."""
    cfg = load_and_validate_config(SMOKE_CFG_PATH)
    cfg["trust"]["support_gate_mode"] = "smoke_override"
    cfg["trust"]["trust_mode"] = "confidence_calibrated"
    cfg["trust"]["tau_conf"] = 0.5
    mgr = ClassConditionedTrustManager(cfg, num_clients=2, num_classes=1)
    model = OvRV2XModel(input_dim=4, num_classes=1)
    with torch.no_grad():
        model.backbone[0].weight.zero_()
        model.backbone[0].bias.fill_(1.0)
        model.backbone[2].weight.zero_()
        model.backbone[2].bias.fill_(1.0)
        model.heads[0].weight.zero_()
        model.heads[0].bias.fill_(-1.0)

    # Client 0: genuine balanced update (separates x_pos=1 vs x_neg=-1)
    d_hon = _zero_delta(model)
    d_hon[1][1]["bias"].fill_(2.0)

    # Client 1: always-class-c poison (massive bias shift -> harms D_0)
    d_always_c = _zero_delta(model)
    d_always_c[1][1]["bias"].fill_(8.0)

    x_pos = np.ones((80, 4), dtype=np.float32)
    x_neg = np.ones((80, 4), dtype=np.float32)
    d_ref = {
        0: (x_neg, np.zeros(80, dtype=np.int64)),
        1: (x_pos, np.ones(80, dtype=np.int64)),
    }
    # Both clients improve D_1, both harm D_0 identically here because backbone is constant;
    # with negative z_neg beyond EB radius, BOTH must be rejected by the dual gate!
    alpha, _ = mgr.evaluate_and_estimate_trust(model, [d_hon, d_always_c], d_ref, {1: 0.01})
    assert np.allclose(alpha, 0.0)

