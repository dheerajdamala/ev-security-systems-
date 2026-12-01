"""VeReMi-Extension data pipeline with strict provenance separation and leakage checks.

Provenance tags:
  - REAL_OBS: Raw BSM columns (pos, spd, acl, hed, sendTime, sender, attackType).
  - DERIVED_FEAT: Kinematic residuals (e_pv, e_va, dt, sudden_app).
  - SIMULATED_RSU: Fixed RSU positions, communication coverage, and RSSI/ToA noise.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


FEATURE_COLS = [
    "pos_x", "pos_y", "spd_x", "spd_y", "acl_x", "acl_y", "hed_x", "hed_y",
    "e_pv", "e_va", "dt", "sudden_app",
]


class BSMDataset(Dataset):
    """PyTorch Dataset wrapping BSM feature vectors and integer class labels."""

    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.x = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


@dataclass
class SplitData:
    train_df: pd.DataFrame
    dref_df: pd.DataFrame
    test_df: pd.DataFrame
    rsu_positions: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    stats: Dict[str, object]


def generate_synthetic_veremi_schema_df(
    num_vehicles: int,
    samples_per_vehicle: int,
    num_classes: int,
    seed: int,
) -> pd.DataFrame:
    """Generate schema-compliant synthetic BSM trajectories for unit/smoke testing.

    Explicitly labeled as synthetic test data (not real VeReMi observations).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for vid in range(num_vehicles):
        # Assign each vehicle either normal (0) or a specific misbehavior class 1..C
        if vid % 2 == 0:
            v_class = 0
        else:
            v_class = 1 + (vid % num_classes)

        px, py = rng.uniform(50.0, 950.0), rng.uniform(50.0, 950.0)
        vx, vy = rng.uniform(5.0, 15.0), rng.uniform(-5.0, 5.0)
        ax, ay = rng.normal(0.0, 0.3), rng.normal(0.0, 0.3)
        t = 0.0

        for step in range(samples_per_vehicle):
            dt = 0.1
            t += dt
            px_true = px + vx * dt + 0.5 * ax * dt * dt
            py_true = py + vy * dt + 0.5 * ay * dt * dt
            vx_true = vx + ax * dt
            vy_true = vy + ay * dt

            # Reported values depend on vehicle's class
            rep_px, rep_py = px_true + rng.normal(0, 0.4), py_true + rng.normal(0, 0.4)
            rep_vx, rep_vy = vx_true + rng.normal(0, 0.2), vy_true + rng.normal(0, 0.2)
            rep_ax, rep_ay = ax, ay
            if v_class == 1:  # Constant position falsification
                rep_px, rep_py = 100.0, 100.0
            elif v_class == 2:  # Random position offset
                rep_px += rng.uniform(25.0, 60.0)
                rep_py += rng.uniform(25.0, 60.0)
            elif v_class >= 3:  # Speed / DoS anomaly
                rep_vx += 25.0 * (v_class - 1)
                rep_vy -= 15.0 * (v_class - 1)

            norm_v = max(1e-6, np.hypot(rep_vx, rep_vy))
            rows.append({
                "sender": int(vid),
                "sendTime": float(t),
                "pos_x": float(rep_px),
                "pos_y": float(rep_py),
                "true_pos_x": float(px_true),
                "true_pos_y": float(py_true),
                "spd_x": float(rep_vx),
                "spd_y": float(rep_vy),
                "acl_x": float(rep_ax),
                "acl_y": float(rep_ay),
                "hed_x": float(rep_vx / norm_v),
                "hed_y": float(rep_vy / norm_v),
                "attackType": int(v_class),
                "provenance": "SYNTHETIC_VEREMI_SCHEMA",
            })
            px, py, vx, vy = px_true, py_true, vx_true, vy_true

    return pd.DataFrame(rows)


def derive_kinematic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive 2-BSM kinematic residuals (e_pv, e_va, dt, sudden_app) per sender."""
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
        dt = max(1e-3, times[i] - times[i - 1])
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


def simulate_rsu_observations(
    df: pd.DataFrame,
    num_rsus: int,
    comm_radius: float,
    sigma_phys: float,
    seed: int,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Overlay simulated fixed RSUs onto trajectories (SIMULATED_RSU provenance)."""
    rng = np.random.default_rng(seed)
    true_x = df["true_pos_x"].to_numpy() if "true_pos_x" in df.columns else df["pos_x"].to_numpy()
    true_y = df["true_pos_y"].to_numpy() if "true_pos_y" in df.columns else df["pos_y"].to_numpy()
    x_lo, x_hi = float(np.quantile(true_x, 0.05)), float(np.quantile(true_x, 0.95))
    y_mid = float(np.median(true_y))
    xs = np.linspace(x_lo, x_hi, num_rsus)
    ys = np.full(num_rsus, y_mid)
    rsu_pos = np.stack([xs, ys], axis=1)
    pts = np.stack([true_x, true_y], axis=1)  # (N, 2)

    dists = np.linalg.norm(pts[:, None, :] - rsu_pos[None, :, :], axis=2)  # (N, K)
    in_range = dists <= comm_radius
    nearest_rsu = np.argmin(dists, axis=1)

    df = df.copy()
    df["sim_rsu_id"] = nearest_rsu
    df["sim_rsu_in_range_count"] = np.maximum(1, in_range.sum(axis=1))
    df["sim_phys_x"] = true_x + rng.normal(0.0, sigma_phys, size=len(df))
    df["sim_phys_y"] = true_y + rng.normal(0.0, sigma_phys, size=len(df))
    return df, rsu_pos


def assert_no_leakage(train_df: pd.DataFrame, dref_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    """Automated assertion preventing sender and temporal leakage across splits."""
    s_train = set(train_df["sender"].unique())
    s_dref = set(dref_df["sender"].unique())
    s_test = set(test_df["sender"].unique())

    if not s_train.isdisjoint(s_test):
        raise AssertionError(f"Sender leakage between train and test: {s_train & s_test}")
    if not s_dref.isdisjoint(s_test):
        raise AssertionError(f"Sender leakage between D_ref and test: {s_dref & s_test}")
    if not s_train.isdisjoint(s_dref):
        raise AssertionError(f"Sender leakage between train and D_ref: {s_train & s_dref}")


def load_and_split_pipeline(cfg: Dict) -> SplitData:
    """Full Week 4 data pipeline with sender-disjoint Train / D_ref / Test isolation."""
    d_cfg = cfg["data"]
    exp_cfg = cfg["experiment"]
    phys_cfg = cfg["physical_evidence"]
    seed = exp_cfg["seed"]

    if d_cfg["source"] == "veremi_csv" and d_cfg["veremi_path"]:
        raw_df = pd.read_csv(d_cfg["veremi_path"], compression="infer")
        if "provenance" not in raw_df.columns:
            raw_df["provenance"] = "REAL_VEREMI_OBS"
    else:
        raw_df = generate_synthetic_veremi_schema_df(
            num_vehicles=d_cfg["num_vehicles"],
            samples_per_vehicle=d_cfg["samples_per_vehicle"],
            num_classes=exp_cfg["num_classes"],
            seed=seed,
        )

    feat_df = derive_kinematic_features(raw_df)
    sim_df, rsu_pos = simulate_rsu_observations(
        feat_df,
        num_rsus=exp_cfg["num_clients"],
        comm_radius=phys_cfg["comm_radius"],
        sigma_phys=phys_cfg["sigma_phys"],
        seed=seed + 1,
    )

    # Optional outlier-safe log1p+clip on e_pv(8), e_va(9), dt(10)
    if d_cfg.get("log_clip_kinematics", False):
        for col_name, cap in [("e_pv", 500.0), ("e_va", 200.0), ("dt", 20.0)]:
            sim_df[col_name] = np.log1p(np.clip(sim_df[col_name].to_numpy(dtype=np.float32), 0.0, cap))

    if "partition" in sim_df.columns:
        train_df = sim_df[sim_df["partition"] == "train"].reset_index(drop=True)
        dref_df = sim_df[sim_df["partition"] == "d_ref"].reset_index(drop=True)
        test_df = sim_df[sim_df["partition"] == "test"].reset_index(drop=True)
    else:
        # Sender-disjoint split
        rng = np.random.default_rng(seed)
        unique_senders = np.array(sorted(sim_df["sender"].unique()))
        rng.shuffle(unique_senders)

        n_send = len(unique_senders)
        n_train = max(1, int(round(n_send * d_cfg["train_ratio"])))
        n_dref = max(1, int(round(n_send * d_cfg["dref_ratio"])))
        train_ids = set(unique_senders[:n_train])
        dref_ids = set(unique_senders[n_train:n_train + n_dref])
        test_ids = set(unique_senders[n_train + n_dref:])

        train_df = sim_df[sim_df["sender"].isin(train_ids)].reset_index(drop=True)
        dref_df = sim_df[sim_df["sender"].isin(dref_ids)].reset_index(drop=True)
        test_df = sim_df[sim_df["sender"].isin(test_ids)].reset_index(drop=True)

    assert_no_leakage(train_df, dref_df, test_df)

    # Normalize features using ONLY train_df statistics (zero test leakage)
    x_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    mean = x_train.mean(axis=0)
    std = np.where(x_train.std(axis=0) < 1e-6, 1.0, x_train.std(axis=0))

    stats = {
        "total_rows": int(len(sim_df)),
        "train_rows": int(len(train_df)),
        "dref_rows": int(len(dref_df)),
        "test_rows": int(len(test_df)),
        "train_class_counts": train_df["attackType"].value_counts().to_dict(),
        "dref_class_counts": dref_df["attackType"].value_counts().to_dict(),
        "test_class_counts": test_df["attackType"].value_counts().to_dict(),
    }

    return SplitData(
        train_df=train_df,
        dref_df=dref_df,
        test_df=test_df,
        rsu_positions=rsu_pos,
        feature_mean=mean,
        feature_std=std,
        stats=stats,
    )

