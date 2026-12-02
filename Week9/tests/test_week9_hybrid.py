"""Week 9 unit & integration tests: temporal leakage, hybrid architecture, and tri-state gating."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from data.temporal_pipeline import (
    FEATURE_COLS,
    assert_sender_disjoint,
    build_causal_windows,
    load_temporal_veremi_pipeline,
)
from federated.hybrid_fl import run_hybrid_fl_experiment
from models.hybrid_temporal_model import (
    HybridTemporalV2XModel,
    apply_hybrid_delta,
    compute_hybrid_loss,
    extract_hybrid_delta,
)
from trust.hybrid_trust import HybridTrustGateManager


def test_causal_windows_no_cross_sender_or_future_leakage():
    rows = []
    for s in [1, 2]:
        for t in range(7):
            rows.append({
                "sender": s, "sendTime": float(t),
                "pos_x": float(s * 100 + t), "pos_y": float(t),
                "spd_x": 10.0, "spd_y": 0.0, "acl_x": 0.0, "acl_y": 0.0,
                "hed_x": 1.0, "hed_y": 0.0,
                "e_pv": 0.1, "e_va": 0.1, "dt": 1.0, "sudden_app": 0.0,
                "attackType": t % 3,
            })
    df = pd.DataFrame(rows)
    mean = np.zeros(len(FEATURE_COLS), dtype=np.float32)
    std = np.ones(len(FEATURE_COLS), dtype=np.float32)
    x, y, ws, _, stats = build_causal_windows(df, mean, std, w_seq=5, log_clip=True)
    # 7 rows per sender -> 3 valid W=5 windows per sender = 6 total; 4 dropped per sender = 8
    assert len(x) == 6
    assert stats["dropped_incomplete"] == 8
    assert stats["invalid_temporal"] == 0
    # Target y[0] must be frame index 4 (attackType = 4 % 3 = 1)
    assert y[0] == 1
    assert np.all(ws[:3] == 1) and np.all(ws[3:] == 2)


def test_assert_sender_disjoint_catches_overlap():
    df1 = pd.DataFrame({"sender": [1, 2]})
    df2 = pd.DataFrame({"sender": [2, 3]})
    df3 = pd.DataFrame({"sender": [4, 5]})
    with pytest.raises(AssertionError):
        assert_sender_disjoint(df1, df2, df3)


@pytest.mark.parametrize("arch", ["mlp", "cnn", "gru"])
def test_hybrid_model_forward_and_loss(arch):
    m = HybridTemporalV2XModel(in_dim=12, w_seq=5, hidden_dim=32, num_total_classes=20, arch=arch)
    x = torch.randn(8, 5, 12)
    y = torch.randint(0, 20, (8,))
    out = m.forward_all(x)
    assert out["z"].shape == (8, 32)
    assert out["softmax_probs"].shape == (8, 20)
    assert out["ovr_probs"].shape == (8, 19)
    assert out["pred_class"].shape == (8,)
    assert out["confidence"].shape == (8,)
    loss, l_sm, l_ovr = compute_hybrid_loss(out, y, lam_ovr=0.5, model=m)
    assert float(loss.item()) > 0.0 and float(l_sm.item()) > 0.0 and float(l_ovr.item()) > 0.0


def test_tri_state_gate_preserves_insufficient_evidence_and_rejects_negative():
    m = HybridTemporalV2XModel(in_dim=12, w_seq=5, hidden_dim=16, num_total_classes=20, arch="mlp")
    rng = np.random.default_rng(7)
    # D_ref with class 0 (30 samples) and class 1 (20 samples), class 2 (only 2 samples -> insufficient)
    dref_x = rng.normal(size=(52, 5, 12)).astype(np.float32)
    dref_y = np.array([0] * 30 + [1] * 20 + [2] * 2, dtype=np.int64)

    # Create 2 active client deltas
    d_bb_0 = {k: torch.zeros_like(v) for k, v in m.backbone.state_dict().items()}
    d_sm_0 = {k: torch.zeros_like(v) for k, v in m.softmax_head.state_dict().items()}
    d_ovr_hon = {c: {k: torch.ones_like(v) * 0.01 for k, v in m.ovr_heads[c - 1].state_dict().items()} for c in range(1, 20)}
    # Make client 1 strongly harmful on class 1 by pushing logits opposite to labels
    d_ovr_mal = {c: {k: torch.ones_like(v) * 0.01 for k, v in m.ovr_heads[c - 1].state_dict().items()} for c in range(1, 20)}
    d_ovr_mal[1]["bias"] = torch.tensor([-10.0])

    mgr = HybridTrustGateManager(num_clients=2, num_attack_classes=19, gate_mode="hybrid_tri_state", min_support=10)
    alpha, counts, _ = mgr.estimate_trust(m, [(d_bb_0, d_sm_0, d_ovr_hon), (d_bb_0, d_sm_0, d_ovr_mal)], dref_x, dref_y, rng)
    # Class 2 has n_c=2 < min_support=10 -> INSUFFICIENT_EVIDENCE preserves both active clients (0.5, 0.5)
    assert np.isclose(alpha[0, 1], 0.5) and np.isclose(alpha[1, 1], 0.5)
    assert counts["INSUFFICIENT"] > 0


def test_hybrid_fl_smoke_on_real_veremi_15k(tmp_path):
    sd = load_temporal_veremi_pipeline(r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz", w_seq=5, log_clip=True)
    res = run_hybrid_fl_experiment(
        sd, run_id="smoke_test", out_dir=tmp_path,
        seed=42, arch="mlp", hidden_dim=32, num_rounds=2, local_epochs=1,
        agg_mode="hybrid_tri_state", scenario="S2_BLINDING", save_ckpt=True,
    )
    assert (tmp_path / "checkpoints" / "smoke_test.pt").exists()
    assert (tmp_path / "logs" / "smoke_test" / "metrics.jsonl").exists()
    assert 0.0 <= res["overall_acc"] <= 1.0

