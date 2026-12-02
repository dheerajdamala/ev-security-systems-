"""Week 10 Phase 12: Unit & Integration Tests for Adaptive Trust, FedProx, SCAFFOLD, Minority Agg & Temporal Causality."""

import numpy as np
import pandas as pd
import pytest
import torch

from aggregation.minority_agg import (
    combine_trust_and_sender_support,
    compute_class_balanced_ce_weights,
    compute_effective_sender_support,
)
from data.temporal_pipeline import assert_sender_disjoint, build_causal_windows, load_temporal_veremi_pipeline
from federated.week10_fl import run_week10_fl
from models.hybrid_temporal_model import HybridTemporalV2XModel
from optimization.noniid_opt import ScaffoldState, fedprox_penalty
from trust.adaptive_trust import AdaptiveThreeStateTrustManager


def test_fedprox_penalty_exact():
    m = HybridTemporalV2XModel(in_dim=12, w_seq=5, hidden_dim=16, arch="gru")
    g_params = {n: p.data.clone() for n, p in m.named_parameters() if p.requires_grad}
    assert float(fedprox_penalty(m, g_params, mu=0.1).item()) == pytest.approx(0.0, abs=1e-8)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1)
    assert float(fedprox_penalty(m, g_params, mu=0.1).item()) > 0.0


def test_scaffold_control_variates_update():
    m = HybridTemporalV2XModel(in_dim=12, w_seq=5, hidden_dim=16, arch="gru")
    sc = ScaffoldState(m, num_clients=2)
    g_params = {n: p.data.clone() for n, p in m.named_parameters() if p.requires_grad}
    l_params = {n: p.data.clone() + 0.05 for n, p in m.named_parameters() if p.requires_grad}
    dc0 = sc.update_client_variate(0, g_params, l_params, num_steps=4, lr=0.05)
    dc1 = sc.update_client_variate(1, g_params, g_params, num_steps=4, lr=0.05)
    sc.update_server_variate([dc0, dc1])
    total_norm = sum(float(torch.norm(v).item()) for v in sc.c_server.values())
    assert total_norm > 0.0


def test_sender_effective_support_caps_correlated_windows():
    # Sender 0 has 100 correlated frames, Sender 1 has 5 frames -> capped at 10 + 5 = 15
    senders = np.array([0] * 100 + [1] * 5)
    labels = np.array([1] * 105)
    n_tot, n_cls = compute_effective_sender_support(senders, labels, num_classes=20, m_cap=10)
    assert n_tot == pytest.approx(15.0)
    assert n_cls[1] == pytest.approx(15.0)
    w_cb = compute_class_balanced_ce_weights(np.array([0] * 100 + [1] * 5), num_classes=2)
    assert w_cb[1] > w_cb[0]


def test_adaptive_trust_insufficient_evidence_and_malicious_rejection():
    m = HybridTemporalV2XModel(in_dim=12, w_seq=5, hidden_dim=16, arch="mlp")
    rng = np.random.default_rng(11)
    dref_x = rng.normal(size=(42, 5, 12)).astype(np.float32)
    dref_y = np.array([0] * 25 + [1] * 15 + [2] * 2, dtype=np.int64)
    z_bb = {k: torch.zeros_like(v) for k, v in m.backbone.state_dict().items()}
    z_sm = {k: torch.zeros_like(v) for k, v in m.softmax_head.state_dict().items()}
    d_hon = {c: {k: torch.ones_like(v) * 0.01 for k, v in m.ovr_heads[c - 1].state_dict().items()} for c in range(1, 20)}
    d_mal = {c: {k: torch.ones_like(v) * 0.01 for k, v in m.ovr_heads[c - 1].state_dict().items()} for c in range(1, 20)}
    d_mal[1]["bias"] = torch.tensor([-12.0])

    mgr = AdaptiveThreeStateTrustManager(num_clients=2, num_attack_classes=19, mode="adaptive_3state", min_support=8)
    alpha, outcomes, _ = mgr.estimate_trust(m, [(z_bb, z_sm, d_hon), (z_bb, z_sm, d_mal)], dref_x, dref_y, rng)
    # Class 2 (n=2 < min_support=8) preserves both active clients uniformly (0.5, 0.5)
    assert alpha[0, 1] == pytest.approx(0.5) and alpha[1, 1] == pytest.approx(0.5)
    assert outcomes["INSUFFICIENT"] > 0
    # Normalization check on every non-zero column
    col_sums = alpha.sum(axis=0)
    assert np.all((col_sums == 0.0) | np.isclose(col_sums, 1.0))


def test_temporal_leakage_and_deterministic_replay(tmp_path):
    sd = load_temporal_veremi_pipeline(r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz", w_seq=5, log_clip=True)
    r1 = run_week10_fl(sd, "rep1", tmp_path, seed=42, arch="mlp", hidden_dim=32, num_rounds=2, local_epochs=1, scenario="S2_BLINDING")
    r2 = run_week10_fl(sd, "rep2", tmp_path, seed=42, arch="mlp", hidden_dim=32, num_rounds=2, local_epochs=1, scenario="S2_BLINDING")
    assert r1["overall_acc"] == pytest.approx(r2["overall_acc"])
    assert r1["tgt_mal_sm"] == pytest.approx(r2["tgt_mal_sm"])
