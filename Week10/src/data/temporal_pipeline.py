"""Week 9 Phase 2: Causal Sender-Disjoint W=5 Temporal Dataset Pipeline."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

FEATURE_COLS = [
    "pos_x", "pos_y", "spd_x", "spd_y", "acl_x", "acl_y", "hed_x", "hed_y",
    "e_pv", "e_va", "dt", "sudden_app",
]


class TemporalBSMDataset(Dataset):
    """PyTorch Dataset wrapping (N, W, F) temporal BSM windows and integer class labels."""

    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        self.x = torch.tensor(windows, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


@dataclass
class TemporalSplitData:
    train_x: np.ndarray
    train_y: np.ndarray
    train_senders: np.ndarray
    train_rsu: np.ndarray
    dref_x: np.ndarray
    dref_y: np.ndarray
    dref_senders: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    test_senders: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    manifest: Dict[str, object]


def derive_kinematic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive causal 2-BSM kinematic residuals (e_pv, e_va, dt, sudden_app) per sender."""
    df = df.sort_values(["sender", "sendTime"]).reset_index(drop=True).copy()
    n = len(df)
    e_pv = np.zeros(n, dtype=np.float32)
    e_va = np.zeros(n, dtype=np.float32)
    dt_arr = np.full(n, 0.1, dtype=np.float32)
    sudden = np.zeros(n, dtype=np.float32)

    senders = df["sender"].to_numpy()
    times = df["sendTime"].to_numpy()
    px, py = df["pos_x"].to_numpy(), df["pos_y"].to_numpy()
    vx, vy = df["spd_x"].to_numpy(), df["spd_y"].to_numpy()
    ax, ay = df["acl_x"].to_numpy(), df["acl_y"].to_numpy()

    for i in range(n):
        if i == 0 or senders[i] != senders[i - 1]:
            sudden[i] = 1.0
            continue
        dt = max(1e-3, float(times[i] - times[i - 1]))
        dt_arr[i] = dt
        pred_px = px[i - 1] + 0.5 * (vx[i - 1] + vx[i]) * dt
        pred_py = py[i - 1] + 0.5 * (vy[i - 1] + vy[i]) * dt
        e_pv[i] = np.hypot(px[i] - pred_px, py[i] - pred_py)

        pred_vx = vx[i - 1] + 0.5 * (ax[i - 1] + ax[i]) * dt
        pred_vy = vy[i - 1] + 0.5 * (ay[i - 1] + ay[i]) * dt
        e_va[i] = np.hypot(vx[i] - pred_vx, vy[i] - pred_vy)

    df["e_pv"] = e_pv
    df["e_va"] = e_va
    df["dt"] = dt_arr
    df["sudden_app"] = sudden
    return df


def assert_sender_disjoint(train_df: pd.DataFrame, dref_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    s_tr = set(train_df["sender"].unique())
    s_dr = set(dref_df["sender"].unique())
    s_te = set(test_df["sender"].unique())
    if not s_tr.isdisjoint(s_te):
        raise AssertionError(f"Sender leakage train<->test: {s_tr & s_te}")
    if not s_dr.isdisjoint(s_te):
        raise AssertionError(f"Sender leakage dref<->test: {s_dr & s_te}")
    if not s_tr.isdisjoint(s_dr):
        raise AssertionError(f"Sender leakage train<->dref: {s_tr & s_dr}")


def build_causal_windows(
    df: pd.DataFrame,
    mean: np.ndarray,
    std: np.ndarray,
    w_seq: int = 5,
    log_clip: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Build causal W-frame windows per sender; target is label of final frame t."""
    df_s = df.sort_values(["sender", "sendTime"]).reset_index(drop=True)
    x_raw = df_s[FEATURE_COLS].to_numpy(dtype=np.float32).copy()
    if log_clip:
        for col_idx, cap in [(8, 500.0), (9, 200.0), (10, 20.0)]:
            x_raw[:, col_idx] = np.log1p(np.clip(x_raw[:, col_idx], 0.0, cap))
    x_norm = ((x_raw - mean) / std).astype(np.float32)

    senders = df_s["sender"].to_numpy()
    times = df_s["sendTime"].to_numpy()
    labels = df_s["attackType"].to_numpy(dtype=np.int64)
    rsu_ids = df_s["sim_rsu_id"].to_numpy(dtype=np.int64) if "sim_rsu_id" in df_s.columns else np.zeros(len(df_s), dtype=np.int64)

    xs, ys, w_senders, w_rsus = [], [], [], []
    dropped_incomplete = 0
    invalid_temporal = 0

    for i in range(len(df_s)):
        if i < w_seq - 1 or senders[i] != senders[i - w_seq + 1]:
            dropped_incomplete += 1
            continue
        t_win = times[i - w_seq + 1:i + 1]
        if np.any(np.diff(t_win) < 0):
            invalid_temporal += 1
            continue
        xs.append(x_norm[i - w_seq + 1:i + 1])
        ys.append(labels[i])
        w_senders.append(senders[i])
        w_rsus.append(rsu_ids[i])

    if not xs:
        return (
            np.empty((0, w_seq, len(FEATURE_COLS)), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            {"dropped_incomplete": dropped_incomplete, "invalid_temporal": invalid_temporal},
        )
    return (
        np.stack(xs, axis=0),
        np.array(ys, dtype=np.int64),
        np.array(w_senders, dtype=np.int64),
        np.array(w_rsus, dtype=np.int64),
        {"dropped_incomplete": dropped_incomplete, "invalid_temporal": invalid_temporal},
    )


def _window_hashes(x: np.ndarray) -> set:
    return {hashlib.sha1(row.tobytes()).hexdigest() for row in x}


def load_temporal_veremi_pipeline(
    veremi_path: str,
    seed: int = 42,
    w_seq: int = 5,
    log_clip: bool = True,
    num_clients: int = 5,
    train_ratio: float = 0.6,
    dref_ratio: float = 0.2,
) -> TemporalSplitData:
    """Load VeReMi CSV.GZ, enforce sender-disjoint splits, normalize on train only, and build W-frame windows."""
    raw_df = pd.read_csv(veremi_path, compression="infer")
    feat_df = derive_kinematic_features(raw_df)

    # Assign deterministic nearest-RSU ID using train-safe quantile or existing partition
    if "partition" in feat_df.columns:
        train_df = feat_df[feat_df["partition"] == "train"].reset_index(drop=True)
        dref_df = feat_df[feat_df["partition"] == "d_ref"].reset_index(drop=True)
        test_df = feat_df[feat_df["partition"] == "test"].reset_index(drop=True)
    else:
        rng = np.random.default_rng(seed)
        unique_senders = np.array(sorted(feat_df["sender"].unique()))
        rng.shuffle(unique_senders)
        n_send = len(unique_senders)
        n_tr = max(1, int(round(n_send * train_ratio)))
        n_dr = max(1, int(round(n_send * dref_ratio)))
        tr_ids = set(unique_senders[:n_tr])
        dr_ids = set(unique_senders[n_tr:n_tr + n_dr])
        te_ids = set(unique_senders[n_tr + n_dr:])
        train_df = feat_df[feat_df["sender"].isin(tr_ids)].reset_index(drop=True)
        dref_df = feat_df[feat_df["sender"].isin(dr_ids)].reset_index(drop=True)
        test_df = feat_df[feat_df["sender"].isin(te_ids)].reset_index(drop=True)

    assert_sender_disjoint(train_df, dref_df, test_df)

    # Assign RSU IDs purely from train_df spatial quantiles (zero test leakage)
    px_tr = train_df["pos_x"].to_numpy()
    rsu_xs = np.linspace(float(np.quantile(px_tr, 0.05)), float(np.quantile(px_tr, 0.95)), num_clients)
    for sub in (train_df, dref_df, test_df):
        sub["sim_rsu_id"] = np.argmin(np.abs(sub["pos_x"].to_numpy()[:, None] - rsu_xs[None, :]), axis=1)

    # Compute normalization stats ONLY from train_df (after optional log_clip)
    x_tr_raw = train_df[FEATURE_COLS].to_numpy(dtype=np.float32).copy()
    if log_clip:
        for col_idx, cap in [(8, 500.0), (9, 200.0), (10, 20.0)]:
            x_tr_raw[:, col_idx] = np.log1p(np.clip(x_tr_raw[:, col_idx], 0.0, cap))
    mean = x_tr_raw.mean(axis=0)
    std = np.where(x_tr_raw.std(axis=0) < 1e-6, 1.0, x_tr_raw.std(axis=0))

    tr_x, tr_y, tr_s, tr_rsu, tr_stats = build_causal_windows(train_df, mean, std, w_seq=w_seq, log_clip=log_clip)
    dr_x, dr_y, dr_s, _, dr_stats = build_causal_windows(dref_df, mean, std, w_seq=w_seq, log_clip=log_clip)
    te_x, te_y, te_s, _, te_stats = build_causal_windows(test_df, mean, std, w_seq=w_seq, log_clip=log_clip)

    h_tr, h_dr, h_te = _window_hashes(tr_x), _window_hashes(dr_x), _window_hashes(te_x)
    cross_dups = len(h_tr & h_te) + len(h_dr & h_te) + len(h_tr & h_dr)
    if cross_dups > 0 and w_seq > 1:
        raise AssertionError(f"Cross-split duplicate temporal windows detected: {cross_dups}")

    missing_cnt = int(raw_df[FEATURE_COLS[:8]].isna().sum().sum())
    manifest = {
        "veremi_path": veremi_path,
        "w_seq": w_seq,
        "log_clip": log_clip,
        "raw_rows": int(len(raw_df)),
        "missing_raw_features": missing_cnt,
        "train_windows": int(len(tr_y)),
        "dref_windows": int(len(dr_y)),
        "test_windows": int(len(te_y)),
        "train_senders": int(len(np.unique(tr_s))),
        "dref_senders": int(len(np.unique(dr_s))),
        "test_senders": int(len(np.unique(te_s))),
        "cross_split_duplicate_windows": cross_dups,
        "train_window_stats": tr_stats,
        "dref_window_stats": dr_stats,
        "test_window_stats": te_stats,
        "train_classes_covered": int(len(np.unique(tr_y))),
        "dref_classes_covered": int(len(np.unique(dr_y))),
        "test_classes_covered": int(len(np.unique(te_y))),
        "train_class_counts": {int(k): int(v) for k, v in zip(*np.unique(tr_y, return_counts=True))},
        "dref_class_counts": {int(k): int(v) for k, v in zip(*np.unique(dr_y, return_counts=True))},
        "test_class_counts": {int(k): int(v) for k, v in zip(*np.unique(te_y, return_counts=True))},
    }

    return TemporalSplitData(
        train_x=tr_x, train_y=tr_y, train_senders=tr_s, train_rsu=tr_rsu,
        dref_x=dr_x, dref_y=dr_y, dref_senders=dr_s,
        test_x=te_x, test_y=te_y, test_senders=te_s,
        feature_mean=mean, feature_std=std, manifest=manifest,
    )
