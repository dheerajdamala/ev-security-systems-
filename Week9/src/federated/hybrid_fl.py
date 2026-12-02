"""Week 9 Phase 4: Hybrid Temporal Federated Learning Engine & Backbone Drift Instrumentation."""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from data.temporal_pipeline import TemporalSplitData
from models.hybrid_temporal_model import (
    HybridTemporalV2XModel,
    apply_hybrid_delta,
    clone_hybrid_model,
    compute_hybrid_loss,
    extract_hybrid_delta,
)
from trust.hybrid_trust import HybridTrustGateManager, clip_tensor_dict
from utils.reproducibility import set_global_seed


def _flatten_dict(d: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.reshape(-1) for v in d.values()])


def _mean_tensor_dicts(dicts: List[Dict[str, torch.Tensor]], weights: np.ndarray) -> Dict[str, torch.Tensor]:
    out = {}
    for k in dicts[0]:
        acc = torch.zeros_like(dicts[0][k])
        for i, w in enumerate(weights):
            if w != 0.0:
                acc = acc + float(w) * dicts[i][k]
        out[k] = acc
    return out


def _coord_median_dicts(dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out = {}
    for k in dicts[0]:
        stacked = torch.stack([d[k] for d in dicts], dim=0)
        out[k] = torch.median(stacked, dim=0).values
    return out


def _local_train_hybrid(
    base_model: HybridTemporalV2XModel,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    lam_ovr: float,
    ce_weights: Optional[torch.Tensor],
    use_softmax: bool,
    detach_ovr_backbone: bool,
) -> HybridTemporalV2XModel:
    local = clone_hybrid_model(base_model)
    if len(x) == 0:
        return local
    local.train()
    opt = torch.optim.Adam(local.parameters(), lr=lr)
    loader = DataLoader(
        TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
        batch_size=batch_size,
        shuffle=True,
    )
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            out = local.forward_all(xb)
            loss, _, _ = compute_hybrid_loss(
                out, yb,
                lam_ovr=lam_ovr,
                ce_weights=ce_weights,
                use_softmax=use_softmax,
                detach_ovr_backbone=detach_ovr_backbone,
                model=local,
            )
            loss.backward()
            opt.step()
    return local


def _apply_attack_to_delta(
    d_bb: Dict[str, torch.Tensor],
    d_sm: Dict[str, torch.Tensor],
    d_ovr: Dict[int, Dict[str, torch.Tensor]],
    scenario: str,
    round_idx: int,
    target_class: int,
    warm_rounds: int = 2,
    blinding_scale: float = 5.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], bool]:
    """Preserve Week 4-8 attack semantics on hybrid model deltas."""
    if scenario == "NONE":
        return d_bb, d_sm, d_ovr, False
    if scenario in ("S3_TF_REPUTATION", "S6_COMBINED") and round_idx <= warm_rounds:
        return d_bb, d_sm, d_ovr, False

    d_bb_m = {k: v.clone() for k, v in d_bb.items()}
    d_sm_m = {k: v.clone() for k, v in d_sm.items()}
    d_ovr_m = {c: {k: v.clone() for k, v in hd.items()} for c, hd in d_ovr.items()}

    # Blinding / poisoning on target class OvR head + softmax target row
    for k in d_ovr_m[target_class]:
        d_ovr_m[target_class][k] = -blinding_scale * d_ovr_m[target_class][k]
    d_sm_m["weight"][target_class] = -blinding_scale * d_sm_m["weight"][target_class]
    d_sm_m["bias"][target_class] = -blinding_scale * d_sm_m["bias"][target_class]

    if scenario == "S7_POISONEDFL":
        for k in d_bb_m:
            d_bb_m[k] = -4.0 * d_bb_m[k]

    return d_bb_m, d_sm_m, d_ovr_m, True


def _compute_drift_metrics(d_bbs: List[Dict[str, torch.Tensor]], agg_bb: Dict[str, torch.Tensor]) -> Dict[str, float]:
    vecs = [_flatten_dict(d) for d in d_bbs]
    norms = [float(torch.norm(v).item()) for v in vecs]
    mean_norm = float(np.mean(norms))
    agg_vec = _flatten_dict(agg_bb)
    agg_norm = float(torch.norm(agg_vec).item())
    cos_sims = []
    for v in vecs:
        nv = float(torch.norm(v).item())
        if nv > 1e-12 and agg_norm > 1e-12:
            cos_sims.append(float(torch.dot(v, agg_vec).item() / (nv * agg_norm)))
    return {
        "mean_client_bb_norm": mean_norm,
        "global_bb_norm": agg_norm,
        "cancellation_ratio": mean_norm / max(1e-12, agg_norm),
        "mean_client_cosine": float(np.mean(cos_sims)) if cos_sims else 0.0,
    }


def _atomic_save_ckpt(state: Dict, ckpt_path: Path) -> None:
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ckpt_path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, ckpt_path)


def run_hybrid_fl_experiment(
    sd: TemporalSplitData,
    run_id: str,
    out_dir: Path,
    seed: int = 42,
    arch: str = "mlp",
    hidden_dim: int = 128,
    num_rounds: int = 8,
    local_epochs: int = 2,
    batch_size: int = 256,
    lr: float = 0.008,
    lam_ovr: float = 0.5,
    use_softmax: bool = True,
    detach_ovr_backbone: bool = False,
    use_class_weights: bool = False,
    agg_mode: str = "hybrid_tri_state",
    backbone_agg: str = "coord_median",
    gate_softmax_rows: bool = True,
    tau_conf: float = 0.05,
    neg_tol: float = 0.05,
    norm_clip_tau: float = 5.0,
    scenario: str = "NONE",
    malicious_frac: float = 0.4,
    ref_mal_frac: float = 0.0,
    target_class: int = 1,
    num_clients: int = 5,
    pred_mode: str = "softmax",
    save_ckpt: bool = True,
) -> Dict:
    """Run a single Hybrid Temporal FL experiment with full logging and checkpointing."""
    t_start = time.perf_counter()
    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    log_dir = out_dir / "logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = log_dir / "metrics.jsonl"

    w_seq = sd.train_x.shape[1]
    in_dim = sd.train_x.shape[2]
    model = HybridTemporalV2XModel(
        in_dim=in_dim, w_seq=w_seq, hidden_dim=hidden_dim, num_total_classes=20, arch=arch
    )

    ce_weights = None
    if use_class_weights:
        counts = np.bincount(sd.train_y, minlength=20).astype(np.float32)
        w = np.sqrt(counts.sum() / np.maximum(1.0, counts))
        w = np.clip(w / w.mean(), 0.25, 4.0)
        ce_weights = torch.tensor(w, dtype=torch.float32)

    # Partition train windows across K RSU clients (by train_rsu if balanced, else sender-disjoint)
    client_data: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(num_clients):
        mask = sd.train_rsu == k
        if mask.sum() < 20:
            # Sender-disjoint fallback balanced partition if spatial RSU bucket is too small
            u_senders = np.array(sorted(np.unique(sd.train_senders)))
            sel_s = set(u_senders[k::num_clients])
            mask = np.isin(sd.train_senders, list(sel_s))
        client_data.append((sd.train_x[mask], sd.train_y[mask]))

    # Malicious clients
    n_mal = 0 if scenario == "NONE" else max(1, int(round(num_clients * malicious_frac)))
    mal_clients = set(range(n_mal))

    # Optional D_ref label noise (S6_COMBINED)
    dref_y = sd.dref_y.copy()
    if ref_mal_frac > 0.0 and len(dref_y) > 0:
        n_flip = int(round(len(dref_y) * ref_mal_frac))
        flip_idx = rng.choice(len(dref_y), size=n_flip, replace=False)
        dref_y[flip_idx] = rng.integers(0, 20, size=n_flip)

    gate_mode_map = {
        "hybrid_ungated": "none",
        "hybrid_hard_w7": "hard_dual_w7",
        "hybrid_soft_w8": "soft_dual_w8",
        "hybrid_tri_state": "hybrid_tri_state",
    }
    trust_mgr = None
    if agg_mode in gate_mode_map:
        trust_mgr = HybridTrustGateManager(
            num_clients=num_clients,
            num_attack_classes=19,
            gate_mode=gate_mode_map[agg_mode],
            tau_conf=tau_conf,
            neg_tol=neg_tol,
        )

    last_metrics = {}
    with open(metrics_file, "w", encoding="utf-8") as f_log:
        for rnd in range(1, num_rounds + 1):
            d_bbs, d_sms, d_ovrs = [], [], []
            active_mal = []
            for k in range(num_clients):
                xk, yk = client_data[k]
                loc = _local_train_hybrid(
                    model, xk, yk, local_epochs, batch_size, lr,
                    lam_ovr=lam_ovr, ce_weights=ce_weights,
                    use_softmax=use_softmax, detach_ovr_backbone=detach_ovr_backbone,
                )
                d_bb, d_sm, d_ovr = extract_hybrid_delta(model, loc)
                is_mal_now = False
                if k in mal_clients:
                    d_bb, d_sm, d_ovr, is_mal_now = _apply_attack_to_delta(
                        d_bb, d_sm, d_ovr, scenario, rnd, target_class
                    )
                if agg_mode in gate_mode_map:
                    d_bb = clip_tensor_dict(d_bb, norm_clip_tau)
                d_bbs.append(d_bb)
                d_sms.append(d_sm)
                d_ovrs.append(d_ovr)
                active_mal.append(is_mal_now)

            # Aggregate
            tri_counts = {"POSITIVE": 0, "NEGATIVE": 0, "INSUFFICIENT": 0}
            if agg_mode in ("fedavg_full", "fedavg_sm_only"):
                w_uni = np.full(num_clients, 1.0 / num_clients)
                agg_bb = _mean_tensor_dicts(d_bbs, w_uni)
                agg_sm = _mean_tensor_dicts(d_sms, w_uni)
                agg_ovr = {c: _mean_tensor_dicts([d[c] for d in d_ovrs], w_uni) for c in range(1, 20)}
                alpha = np.tile(w_uni[:, None], (1, 19))
                w_sm_eff = w_uni.copy()
            elif agg_mode == "fltrust_temporal":
                root_loc = _local_train_hybrid(
                    model, sd.dref_x, dref_y, 1, batch_size, lr,
                    lam_ovr=lam_ovr, ce_weights=ce_weights,
                    use_softmax=use_softmax, detach_ovr_backbone=detach_ovr_backbone,
                )
                r_bb, r_sm, r_ovr = extract_hybrid_delta(model, root_loc)
                r_vec = torch.cat([_flatten_dict(r_bb), _flatten_dict(r_sm)])
                r_norm = float(torch.norm(r_vec).item())
                ts = np.zeros(num_clients, dtype=np.float64)
                norms_c = np.ones(num_clients, dtype=np.float64)
                for k in range(num_clients):
                    c_vec = torch.cat([_flatten_dict(d_bbs[k]), _flatten_dict(d_sms[k])])
                    cn = float(torch.norm(c_vec).item())
                    norms_c[k] = cn
                    if cn > 1e-12 and r_norm > 1e-12:
                        ts[k] = max(0.0, float(torch.dot(c_vec, r_vec).item() / (cn * r_norm)))
                w_fl = (ts / ts.sum()) if ts.sum() > 0 else np.zeros(num_clients)
                agg_bb = _mean_tensor_dicts(
                    [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_bbs[i].items()} for i in range(num_clients)],
                    w_fl,
                )
                agg_sm = _mean_tensor_dicts(
                    [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_sms[i].items()} for i in range(num_clients)],
                    w_fl,
                )
                agg_ovr = {
                    c: _mean_tensor_dicts(
                        [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_ovrs[i][c].items()} for i in range(num_clients)],
                        w_fl,
                    )
                    for c in range(1, 20)
                }
                alpha = np.tile(w_fl[:, None], (1, 19))
                w_sm_eff = w_fl.copy()
            else:
                # Hybrid split aggregation: backbone + softmax + class-conditioned OvR trust gating
                client_deltas = [(d_bbs[i], d_sms[i], d_ovrs[i]) for i in range(num_clients)]
                alpha, tri_counts, _ = trust_mgr.estimate_trust(model, client_deltas, sd.dref_x, dref_y, rng)
                w_uni = np.full(num_clients, 1.0 / num_clients)
                if backbone_agg == "coord_median":
                    agg_bb = _coord_median_dicts(d_bbs)
                    agg_sm = _coord_median_dicts(d_sms)
                elif backbone_agg == "fltrust":
                    root_loc = _local_train_hybrid(
                        model, sd.dref_x, dref_y, 1, batch_size, lr,
                        lam_ovr=lam_ovr, ce_weights=ce_weights,
                        use_softmax=use_softmax, detach_ovr_backbone=detach_ovr_backbone,
                    )
                    r_bb, r_sm, _ = extract_hybrid_delta(model, root_loc)
                    r_vec = torch.cat([_flatten_dict(r_bb), _flatten_dict(r_sm)])
                    r_norm = float(torch.norm(r_vec).item())
                    ts = np.zeros(num_clients, dtype=np.float64)
                    norms_c = np.ones(num_clients, dtype=np.float64)
                    for k in range(num_clients):
                        c_vec = torch.cat([_flatten_dict(d_bbs[k]), _flatten_dict(d_sms[k])])
                        cn = float(torch.norm(c_vec).item())
                        norms_c[k] = cn
                        if cn > 1e-12 and r_norm > 1e-12:
                            ts[k] = max(0.0, float(torch.dot(c_vec, r_vec).item() / (cn * r_norm)))
                    w_fl = (ts / ts.sum()) if ts.sum() > 0 else np.zeros(num_clients)
                    agg_bb = _mean_tensor_dicts(
                        [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_bbs[i].items()} for i in range(num_clients)],
                        w_fl,
                    )
                    agg_sm = _mean_tensor_dicts(
                        [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_sms[i].items()} for i in range(num_clients)],
                        w_fl,
                    )
                else:
                    agg_bb = _mean_tensor_dicts(d_bbs, w_uni)
                    agg_sm = _mean_tensor_dicts(d_sms, w_uni)

                if gate_softmax_rows:
                    for c in range(1, 20):
                        w_c = alpha[:, c - 1]
                        agg_sm["weight"][c] = sum(float(w_c[i]) * d_sms[i]["weight"][c] for i in range(num_clients))
                        agg_sm["bias"][c] = sum(float(w_c[i]) * d_sms[i]["bias"][c] for i in range(num_clients))

                agg_ovr = {
                    c: _mean_tensor_dicts([d[c] for d in d_ovrs], alpha[:, c - 1])
                    for c in range(1, 20)
                }
                w_sm_eff = alpha[:, target_class - 1] if gate_softmax_rows else w_uni

            model = apply_hybrid_delta(model, agg_bb, agg_sm, agg_ovr)
            drift = _compute_drift_metrics(d_bbs, agg_bb)

            mal_idx = [i for i, m in enumerate(active_mal) if m]
            hon_idx = [i for i, m in enumerate(active_mal) if not m]
            tgt_mal_w_ovr = float(alpha[mal_idx, target_class - 1].sum()) if mal_idx else 0.0
            tgt_mal_w_sm = float(w_sm_eff[mal_idx].sum()) if mal_idx else 0.0
            mean_mal_w_ovr = float(alpha[mal_idx, :].sum(axis=0).mean()) if mal_idx else 0.0
            hon_acc = float((alpha[hon_idx, :] > 1e-6).mean()) if hon_idx else 0.0
            mal_acc = float((alpha[mal_idx, :] > 1e-6).mean()) if mal_idx else 0.0

            rec = {
                "round": rnd,
                "tgt_mal_w_ovr": tgt_mal_w_ovr,
                "tgt_mal_w_sm": tgt_mal_w_sm,
                "mean_mal_w_ovr": mean_mal_w_ovr,
                "honest_acceptance_rate": hon_acc,
                "malicious_acceptance_rate": mal_acc,
                "far": mal_acc,
                "frr": 1.0 - hon_acc if hon_idx else 0.0,
                **drift,
                **{f"tri_{k.lower()}": v for k, v in tri_counts.items()},
            }
            f_log.write(json.dumps(rec) + "\n")
            last_metrics = rec

    train_time_s = time.perf_counter() - t_start

    # Final Test Evaluation
    t_inf = time.perf_counter()
    model.eval()
    with torch.no_grad():
        yp = model.predict_classes(torch.tensor(sd.test_x, dtype=torch.float32), mode=pred_mode).numpy()
    infer_time_s = time.perf_counter() - t_inf

    labels = list(range(20))
    recs = recall_score(sd.test_y, yp, labels=labels, average=None, zero_division=0)
    tgt_mask = sd.test_y == target_class
    asr = float((yp[tgt_mask] != target_class).mean()) if tgt_mask.sum() > 0 else 0.0

    if save_ckpt:
        _atomic_save_ckpt(
            {"run_id": run_id, "state_dict": model.state_dict(), "last_metrics": last_metrics},
            out_dir / "checkpoints" / f"{run_id}.pt",
        )

    return {
        "run_id": run_id,
        "seed": seed,
        "scenario": scenario,
        "agg_mode": agg_mode,
        "arch": arch,
        "overall_acc": float(accuracy_score(sd.test_y, yp)),
        "macro_f1": float(f1_score(sd.test_y, yp, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(sd.test_y, yp, labels=labels, average="weighted", zero_division=0)),
        "worst_class_recall": float(np.min(recs[1:])),
        "nonzero_attack_classes": int((recs[1:] > 0).sum()),
        "target_class_recall": float(recs[target_class]),
        "asr": asr,
        "tgt_mal_w_ovr": last_metrics["tgt_mal_w_ovr"],
        "tgt_mal_w_sm": last_metrics["tgt_mal_w_sm"],
        "mean_mal_w_ovr": last_metrics["mean_mal_w_ovr"],
        "honest_acc": last_metrics["honest_acceptance_rate"],
        "mal_acc": last_metrics["malicious_acceptance_rate"],
        "far": last_metrics["far"],
        "frr": last_metrics["frr"],
        "mean_client_bb_norm": last_metrics["mean_client_bb_norm"],
        "global_bb_norm": last_metrics["global_bb_norm"],
        "cancellation_ratio": last_metrics["cancellation_ratio"],
        "mean_client_cosine": last_metrics["mean_client_cosine"],
        "train_time_s": round(train_time_s, 3),
        "infer_time_s": round(infer_time_s, 4),
    }

