"""Phase 5: Controlled Model Capacity, Outlier-Safe Preprocessing, Loss & Temporal Recovery."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from data.veremi_pipeline import FEATURE_COLS, load_and_split_pipeline
from models.ovr_model import OvRV2XModel, compute_ovr_loss
from utils.reproducibility import load_and_validate_config, set_global_seed


OUT_DIR = Path(r"E:\final\Week8\outputs\diagnostics")
CFG_PATH = r"E:\final\Week8\configs\week7_real_veremi.yaml"


def _prep_features(df: pd.DataFrame, mean=None, std=None, log_clip: bool = False):
    x = df[FEATURE_COLS].to_numpy(dtype=np.float32).copy()
    if log_clip:
        # Columns 8, 9, 10 are e_pv, e_va, dt
        for col_idx, cap in [(8, 500.0), (9, 200.0), (10, 20.0)]:
            x[:, col_idx] = np.log1p(np.clip(x[:, col_idx], 0.0, cap))
    if mean is None:
        mean = x.mean(axis=0)
        std = np.where(x.std(axis=0) < 1e-6, 1.0, x.std(axis=0))
    return ((x - mean) / std).astype(np.float32), mean, std


def _build_temporal_windows(df: pd.DataFrame, mean: np.ndarray, std: np.ndarray, w_seq: int = 5):
    """Build sender-disjoint W_seq=5 consecutive BSM windows (flattened for Temporal MLP & 1D-CNN)."""
    df_s = df.sort_values(["sender", "sendTime"]).reset_index(drop=True)
    x_norm, _, _ = _prep_features(df_s, mean, std, log_clip=True)
    senders = df_s["sender"].to_numpy()
    labels = df_s["attackType"].to_numpy(dtype=np.int64)
    xs, ys = [], []
    for i in range(w_seq - 1, len(df_s)):
        if senders[i] == senders[i - w_seq + 1]:
            xs.append(x_norm[i - w_seq + 1:i + 1])
            ys.append(labels[i])
    return np.stack(xs, axis=0), np.array(ys, dtype=np.int64)


class Temporal1DCNN(nn.Module):
    def __init__(self, in_ch: int, num_classes: int = 19, hidden: int = 64):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = nn.Sequential(
            nn.Conv1d(in_ch, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.heads = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(num_classes)])

    def forward_logits(self, x):
        # x: (B, W, F) -> (B, F, W)
        feat = self.backbone(x.transpose(1, 2))
        return torch.cat([h(feat) for h in self.heads], dim=1)

    def predict_classes(self, x, threshold=0.5):
        probs = torch.sigmoid(self.forward_logits(x))
        mp, mi = torch.max(probs, dim=1)
        return torch.where(mp >= threshold, mi + 1, torch.zeros_like(mi))


def train_eval_ovr(model, x_tr, y_tr, x_val, y_val, x_te, y_te, pw_cap: float = 10.0, epochs: int = 20, lr: float = 0.005, batch_size: int = 256):
    set_global_seed(42)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)), batch_size=batch_size, shuffle=True)
    best_v, best_st = float("inf"), None

    def _loss(logits, y):
        loss = torch.tensor(0.0)
        for c in range(1, 20):
            tc = (y == c).float()
            npos = float(tc.sum().item())
            nneg = float(len(tc) - npos)
            pw = min(pw_cap, nneg / max(1.0, npos)) if npos > 0 else 1.0
            loss = loss + nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw]))(logits[:, c - 1], tc)
        return loss / 19.0

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            l = _loss(model.forward_logits(xb), yb)
            l.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(_loss(model.forward_logits(torch.tensor(x_val)), torch.tensor(y_val)).item())
            if vl < best_v:
                best_v = vl
                best_st = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        yp = model.predict_classes(torch.tensor(x_te)).numpy()
    labels = list(range(20))
    recs = recall_score(y_te, yp, labels=labels, average=None, zero_division=0)
    return {
        "acc": round(float(accuracy_score(y_te, yp)), 4),
        "macro_f1": round(float(f1_score(y_te, yp, labels=labels, average="macro", zero_division=0)), 4),
        "worst_class_recall": round(float(np.min(recs[1:])), 4),
        "nonzero_attack_classes": int((recs[1:] > 0).sum()),
    }


def main():
    cfg = load_and_validate_config(CFG_PATH)
    cfg["data"]["veremi_path"] = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
    sd = load_and_split_pipeline(cfg)
    y_tr = sd.train_df["attackType"].to_numpy(dtype=np.int64)
    y_val = sd.dref_df["attackType"].to_numpy(dtype=np.int64)
    y_te = sd.test_df["attackType"].to_numpy(dtype=np.int64)

    rows = []
    # Exp A: Capacity (raw z-score)
    x_tr_raw, m_r, s_r = _prep_features(sd.train_df, log_clip=False)
    x_val_raw, _, _ = _prep_features(sd.dref_df, m_r, s_r, log_clip=False)
    x_te_raw, _, _ = _prep_features(sd.test_df, m_r, s_r, log_clip=False)
    for h in [32, 64, 128, 256]:
        res = train_eval_ovr(OvRV2XModel(12, 19, h), x_tr_raw, y_tr, x_val_raw, y_val, x_te_raw, y_te)
        rows.append({"exp": "A_capacity_raw", "config": f"hidden={h}", **res})

    # Exp B: Outlier-safe log1p + clip + bounded pos_weight
    x_tr_lc, m_lc, s_lc = _prep_features(sd.train_df, log_clip=True)
    x_val_lc, _, _ = _prep_features(sd.dref_df, m_lc, s_lc, log_clip=True)
    x_te_lc, _, _ = _prep_features(sd.test_df, m_lc, s_lc, log_clip=True)
    for pw in [1.0, 3.0, 5.0, 10.0]:
        res = train_eval_ovr(OvRV2XModel(12, 19, 128), x_tr_lc, y_tr, x_val_lc, y_val, x_te_lc, y_te, pw_cap=pw)
        rows.append({"exp": "B_logclip_pw", "config": f"h128_pw={pw}", **res})

    # Exp D: Temporal windows (W=5 consecutive BSMs, sender-disjoint)
    xw_tr, yw_tr = _build_temporal_windows(sd.train_df, m_lc, s_lc, w_seq=5)
    xw_val, yw_val = _build_temporal_windows(sd.dref_df, m_lc, s_lc, w_seq=5)
    xw_te, yw_te = _build_temporal_windows(sd.test_df, m_lc, s_lc, w_seq=5)
    res_tmlp = train_eval_ovr(
        OvRV2XModel(12 * 5, 19, 128),
        xw_tr.reshape(len(xw_tr), -1), yw_tr,
        xw_val.reshape(len(xw_val), -1), yw_val,
        xw_te.reshape(len(xw_te), -1), yw_te,
        pw_cap=5.0,
    )
    rows.append({"exp": "D_temporal_W5", "config": "TemporalMLP_128", **res_tmlp})

    res_cnn = train_eval_ovr(Temporal1DCNN(12, 19, 64), xw_tr, yw_tr, xw_val, yw_val, xw_te, yw_te, pw_cap=5.0)
    rows.append({"exp": "D_temporal_W5", "config": "Temporal1DCNN_64", **res_cnn})

    df_out = pd.DataFrame(rows)
    df_out.to_csv(OUT_DIR / "phase5_model_recovery.csv", index=False)
    print(df_out.to_string(index=False))


if __name__ == "__main__":
    main()

