"""Week 11 Unit & Integration Tests."""

import numpy as np
from data.temporal_pipeline import load_temporal_veremi_pipeline
from federated.week11_fl import run_week11_fl


def test_week11_partial_participation_and_dirichlet_disjoint(tmp_path):
    sd = load_temporal_veremi_pipeline(r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz", w_seq=5, log_clip=True)
    res = run_week11_fl(
        sd, "w11_smoke", tmp_path, seed=42, arch="mlp", hidden_dim=32,
        num_rounds=2, local_epochs=1, num_clients=6, participation_rate=0.5,
        dirichlet_alpha=0.5, scenario="S2_BLINDING", val_select=True, save_ckpt=True,
    )
    assert res["comm_bytes_round"] > 0 and res["ckpt_bytes"] > 0
    assert 0.0 <= res["overall_acc"] <= 1.0
    assert not np.isnan(res["hon_acc"])
