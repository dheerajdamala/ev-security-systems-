"""Phase 3 (Centralized Upper Bound) & Phase 4 (FedAvg Failure Diagnosis)."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from data.veremi_pipeline import FEATURE_COLS, load_and_split_pipeline
from federated.fl_core import aggregate_fedavg, evaluate_on_test, partition_rsus_dirichlet, train_local_rsu
from models.ovr_model import OvRV2XModel, apply_delta, compute_ovr_loss
from utils.reproducibility import load_and_validate_config, set_global_seed


OUT_DIR = Path(r"E:\final\Week8\outputs\diagnostics")
CFG_PATH = r"E:\final\Week8\configs\week7_real_veremi.yaml"


class CentralizedCEModel(nn.Module):
    def __init__(self, in_dim: int, hidden: int, num_classes: int = 20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def eval_preds(y_true, y_pred, name: str, elapsed: float):
    labels = list(range(20))
    recs = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "model": name,
        "acc": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "worst_class_recall": round(float(np.min(recs[1:])), 4),
        "class0_recall": round(float(recs[0]), 4),
        "time_s": round(elapsed, 2),
    }


def run_phase3_centralized():
    print("=== PHASE 3: CENTRALIZED UPPER BOUND ===")
    cfg = load_and_validate_config(CFG_PATH)
    cfg["data"]["veremi_path"] = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
    set_global_seed(42)
    sd = load_and_split_pipeline(cfg)

    def _norm(df):
        return ((df[FEATURE_COLS].to_numpy(dtype=np.float32) - sd.feature_mean) / sd.feature_std)

    x_tr, y_tr = _norm(sd.train_df), sd.train_df["attackType"].to_numpy(dtype=np.int64)
    x_val, y_val = _norm(sd.dref_df), sd.dref_df["attackType"].to_numpy(dtype=np.int64)
    x_te, y_te = _norm(sd.test_df), sd.test_df["attackType"].to_numpy(dtype=np.int64)

    results = []
    # 1. Existing 32-unit OvR MLP (Centralized)
    for hidden, mode in [(32, "ovr_balanced"), (128, "ovr_balanced"), (32, "ce_standard"), (128, "ce_weighted"), (256, "ce_weighted")]:
        set_global_seed(42)
        t0 = time.perf_counter()
        if mode == "ovr_balanced":
            m = OvRV2XModel(len(FEATURE_COLS), 19, hidden_dim=hidden)
        else:
            m = CentralizedCEModel(len(FEATURE_COLS), hidden, 20)
            if mode == "ce_weighted":
                counts = np.bincount(y_tr, minlength=20)
                w = np.clip(counts.max() / np.maximum(1, counts), 1.0, 5.0)
                crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
            else:
                crit = nn.CrossEntropyLoss()

        opt = torch.optim.Adam(m.parameters(), lr=0.005)
        loader = DataLoader(TensorDataset(torch.tensor(x_tr), torch.tensor(y_tr)), batch_size=256, shuffle=True)
        best_val_loss = float("inf")
        best_state = None
        for ep in range(25):
            m.train()
            for xb, yb in loader:
                opt.zero_grad()
                loss = compute_ovr_loss(m.forward_logits(xb), yb) if mode == "ovr_balanced" else crit(m(xb), yb)
                loss.backward()
                opt.step()
            m.eval()
            with torch.no_grad():
                xv, yv = torch.tensor(x_val), torch.tensor(y_val)
                vloss = float((compute_ovr_loss(m.forward_logits(xv), yv) if mode == "ovr_balanced" else crit(m(xv), yv)).item())
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    best_state = {k: v.clone() for k, v in m.state_dict().items()}
        m.load_state_dict(best_state)
        m.eval()
        with torch.no_grad():
            xt = torch.tensor(x_te)
            yp = m.predict_classes(xt).numpy() if mode == "ovr_balanced" else m(xt).argmax(dim=1).numpy()
        results.append(eval_preds(y_te, yp, f"MLP_{hidden}_{mode}", time.perf_counter() - t0))

    # 2. Tree-based upper bound: HistGradientBoostingClassifier
    t0 = time.perf_counter()
    hgb = HistGradientBoostingClassifier(max_iter=150, random_state=42)
    hgb.fit(x_tr, y_tr)
    yp_hgb = hgb.predict(x_te)
    results.append(eval_preds(y_te, yp_hgb, "HistGradientBoosting", time.perf_counter() - t0))

    df_res = pd.DataFrame(results)
    df_res.to_csv(OUT_DIR / "phase3_centralized_upper_bound.csv", index=False)
    print(df_res.to_string(index=False))


def run_phase4_fedavg_diag():
    print("\n=== PHASE 4: FEDAVG ROUND-BY-ROUND DIAGNOSTICS ===")
    cfg = load_and_validate_config(CFG_PATH)
    cfg["data"]["veremi_path"] = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
    set_global_seed(42)
    sd = load_and_split_pipeline(cfg)
    rsu_ds = partition_rsus_dirichlet(sd, 10, cfg["data"]["dirichlet_alpha"], 42)
    model = OvRV2XModel(len(FEATURE_COLS), 19, hidden_dim=32)

    diag_rows = []
    for t in range(1, 16):
        deltas = [train_local_rsu(model, rsu_ds[i], 2, 256, 0.008) for i in range(10)]
        phi_norms = [float(torch.sqrt(sum((v * v).sum() for v in d_phi.values())).item()) for d_phi, _ in deltas]
        head_norms = [float(torch.sqrt(sum((v * v).sum() for c in d_h for v in d_h[c].values())).item()) for _, d_h in deltas]
        d_phi_agg, d_heads_agg = aggregate_fedavg(deltas)
        agg_phi_norm = float(torch.sqrt(sum((v * v).sum() for v in d_phi_agg.values())).item())
        model = apply_delta(model, d_phi_agg, d_heads_agg)
        m = evaluate_on_test(model, sd)
        diag_rows.append({
            "round": t,
            "acc": round(m["overall_acc"], 4),
            "macro_f1": round(m["macro_f1"], 4),
            "worst_rec": round(m["worst_class_recall"], 4),
            "mean_client_phi_norm": round(float(np.mean(phi_norms)), 4),
            "agg_phi_norm": round(agg_phi_norm, 4),
            "mean_client_head_norm": round(float(np.mean(head_norms)), 4),
        })
    df_f = pd.DataFrame(diag_rows)
    df_f.to_csv(OUT_DIR / "phase4_fedavg_diagnostics.csv", index=False)
    print(df_f.to_string(index=False))


if __name__ == "__main__":
    run_phase3_centralized()
    run_phase4_fedavg_diag()

