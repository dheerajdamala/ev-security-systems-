"""Week 10 Phase 2: Per-Layer Non-IID Update Cancellation & Drift Diagnostics (GRU W=5)."""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from data.temporal_pipeline import load_temporal_veremi_pipeline
from models.hybrid_temporal_model import (
    HybridTemporalV2XModel,
    apply_hybrid_delta,
    clone_hybrid_model,
    compute_hybrid_loss,
    extract_hybrid_delta,
)
from utils.reproducibility import set_global_seed

VEREMI_15K = r"E:\final\Week7\outputs\metrics\real_veremi_15k.csv.gz"
DIAG_DIR = Path(r"E:\final\Week10\outputs\diagnostics")


def _layer_group(param_name: str) -> str:
    if "gru" in param_name:
        return "gru_recurrent"
    if "proj" in param_name:
        return "gru_proj"
    if "softmax" in param_name:
        return "softmax_head"
    return "ovr_heads"


def main():
    set_global_seed(42)
    sd = load_temporal_veremi_pipeline(VEREMI_15K, seed=42, w_seq=5, log_clip=True)
    num_clients = 5

    # Partition clients cleanly (by train_rsu with sender-disjoint fallback)
    client_data = []
    c_stats = []
    for k in range(num_clients):
        mask = sd.train_rsu == k
        if mask.sum() < 20:
            u_s = np.array(sorted(np.unique(sd.train_senders)))
            sel = set(u_s[k::num_clients])
            mask = np.isin(sd.train_senders, list(sel))
        xk, yk, sk = sd.train_x[mask], sd.train_y[mask], sd.train_senders[mask]
        client_data.append((xk, yk))
        c_stats.append({
            "client": k,
            "windows": int(len(yk)),
            "unique_senders": int(len(np.unique(sk))),
            "classes_present": int(len(np.unique(yk))),
            "normal_frac": round(float((yk == 0).mean()), 4),
        })
    pd.DataFrame(c_stats).to_csv(DIAG_DIR / "phase2_client_stats.csv", index=False)

    model = HybridTemporalV2XModel(in_dim=12, w_seq=5, hidden_dim=128, num_total_classes=20, arch="gru")
    layer_rows, round_rows = [], []

    for rnd in range(1, 11):
        client_full_deltas = []
        for k in range(num_clients):
            xk, yk = client_data[k]
            loc = clone_hybrid_model(model)
            loc.train()
            opt = torch.optim.Adam(loc.parameters(), lr=0.008)
            loader = DataLoader(
                TensorDataset(torch.tensor(xk, dtype=torch.float32), torch.tensor(yk, dtype=torch.long)),
                batch_size=256, shuffle=True,
            )
            for _ in range(2):
                for xb, yb in loader:
                    opt.zero_grad()
                    loss, _, _ = compute_hybrid_loss(loc.forward_all(xb), yb, lam_ovr=0.5, model=loc)
                    loss.backward()
                    opt.step()
            st_b, st_l = model.state_dict(), loc.state_dict()
            client_full_deltas.append({p: st_l[p] - st_b[p] for p in st_b})

        # Per-layer cancellation & pairwise cosine
        weights = np.full(num_clients, 1.0 / num_clients)
        groups = {"gru_recurrent": [], "gru_proj": [], "softmax_head": [], "ovr_heads": []}
        for p in model.state_dict():
            groups[_layer_group(p)].append(p)

        for gname, pnames in groups.items():
            vecs = [torch.cat([client_full_deltas[i][p].reshape(-1) for p in pnames]) for i in range(num_clients)]
            norms = [float(torch.norm(v).item()) for v in vecs]
            agg_v = sum(weights[i] * vecs[i] for i in range(num_clients))
            agg_norm = float(torch.norm(agg_v).item())
            r_cancel = sum(weights[i] * norms[i] for i in range(num_clients)) / (agg_norm + 1e-12)
            pair_cos = []
            for i in range(num_clients):
                for j in range(i + 1, num_clients):
                    ni, nj = norms[i], norms[j]
                    if ni > 1e-12 and nj > 1e-12:
                        pair_cos.append(float(torch.dot(vecs[i], vecs[j]).item() / (ni * nj)))
            layer_rows.append({
                "round": rnd, "layer_group": gname,
                "mean_client_norm": round(float(np.mean(norms)), 4),
                "agg_norm": round(agg_norm, 4),
                "r_cancel": round(r_cancel, 4),
                "mean_pairwise_cos": round(float(np.mean(pair_cos)) if pair_cos else 0.0, 4),
            })

        # Apply FedAvg update
        new_st = model.state_dict()
        for p in new_st:
            new_st[p] = new_st[p] + sum(weights[i] * client_full_deltas[i][p] for i in range(num_clients))
        model.load_state_dict(new_st)

        # Evaluate on D_ref
        model.eval()
        with torch.no_grad():
            out_v = model.forward_all(torch.tensor(sd.dref_x, dtype=torch.float32))
            val_loss, _, _ = compute_hybrid_loss(out_v, torch.tensor(sd.dref_y, dtype=torch.long), lam_ovr=0.5, model=model)
            yp = out_v["pred_class"].numpy()
        recs = recall_score(sd.dref_y, yp, labels=list(range(20)), average=None, zero_division=0)
        round_rows.append({
            "round": rnd,
            "val_loss": round(float(val_loss.item()), 4),
            "val_acc": round(float(accuracy_score(sd.dref_y, yp)), 4),
            "val_macro_f1": round(float(f1_score(sd.dref_y, yp, labels=list(range(20)), average="macro", zero_division=0)), 4),
            "val_worst_recall": round(float(np.min(recs[1:])), 4),
            "nonzero_classes": int((recs[1:] > 0).sum()),
        })

    ldf = pd.DataFrame(layer_rows)
    rdf = pd.DataFrame(round_rows)
    ldf.to_csv(DIAG_DIR / "phase2_layer_cancellation.csv", index=False)
    rdf.to_csv(DIAG_DIR / "phase2_round_diagnostics.csv", index=False)
    print("=== PHASE 2 CLIENT STATS ===")
    print(pd.DataFrame(c_stats).to_string(index=False))
    print("=== PHASE 2 MEAN LAYER CANCELLATION (ROUNDS 1-10) ===")
    print(ldf.groupby("layer_group")[["mean_client_norm", "agg_norm", "r_cancel", "mean_pairwise_cos"]].mean().round(4).to_string())
    print("=== PHASE 2 ROUND TRAJECTORY ===")
    print(rdf.to_string(index=False))


if __name__ == "__main__":
    main()
