"""Week 10 Phase 6: Integrated Adaptive Trust + Non-IID Optimization + Minority-Aware FL."""

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch.utils.data import DataLoader, TensorDataset

from aggregation.minority_agg import (
    combine_trust_and_sender_support,
    compute_class_balanced_ce_weights,
    compute_effective_sender_support,
)
from data.temporal_pipeline import TemporalSplitData
from models.hybrid_temporal_model import (
    HybridTemporalV2XModel,
    apply_hybrid_delta,
    clone_hybrid_model,
    compute_hybrid_loss,
    extract_hybrid_delta,
)
from optimization.noniid_opt import ScaffoldState, fedprox_penalty
from trust.adaptive_trust import AdaptiveThreeStateTrustManager
from utils.reproducibility import set_global_seed


def _flatten(d: Dict[str, torch.Tensor]) -> torch.Tensor:
    return torch.cat([v.reshape(-1) for v in d.values()])


def _weighted_mean_dicts(dicts: List[Dict[str, torch.Tensor]], weights: np.ndarray) -> Dict[str, torch.Tensor]:
    out = {}
    for k in dicts[0]:
        acc = torch.zeros_like(dicts[0][k])
        for i, w in enumerate(weights):
            if w != 0.0:
                acc = acc + float(w) * dicts[i][k]
        out[k] = acc
    return out


def _coord_median_dicts(dicts: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {k: torch.median(torch.stack([d[k] for d in dicts], dim=0), dim=0).values for k in dicts[0]}


def _local_train_w10(
    base_model: HybridTemporalV2XModel,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    lam_ovr: float,
    ce_weights: Optional[torch.Tensor],
    opt_mode: str = "none",
    mu: float = 0.01,
    scaffold: Optional[ScaffoldState] = None,
    client_id: int = 0,
) -> Tuple[HybridTemporalV2XModel, int]:
    local = clone_hybrid_model(base_model)
    if len(x) == 0:
        return local, 0
    global_params = {n: p.data.clone() for n, p in base_model.named_parameters() if p.requires_grad}
    local.train()
    if opt_mode == "scaffold":
        opt = torch.optim.SGD(local.parameters(), lr=lr)
    else:
        opt = torch.optim.Adam(local.parameters(), lr=lr)

    loader = DataLoader(
        TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
        batch_size=batch_size, shuffle=True,
    )
    steps = 0
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            out = local.forward_all(xb)
            loss, _, _ = compute_hybrid_loss(out, yb, lam_ovr=lam_ovr, ce_weights=ce_weights, model=local)
            if opt_mode == "fedprox" and mu > 0.0:
                loss = loss + fedprox_penalty(local, global_params, mu)
            loss.backward()
            if opt_mode == "scaffold" and scaffold is not None:
                scaffold.apply_gradient_correction(local, client_id)
            opt.step()
            steps += 1
    return local, steps


def _apply_attack(
    d_bb: Dict[str, torch.Tensor],
    d_sm: Dict[str, torch.Tensor],
    d_ovr: Dict[int, Dict[str, torch.Tensor]],
    scenario: str,
    rnd: int,
    target_class: int = 1,
    warm_rounds: int = 2,
    blinding_scale: float = 5.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], bool]:
    if scenario == "NONE":
        return d_bb, d_sm, d_ovr, False
    if scenario in ("S3_TF_REPUTATION", "S6_COMBINED") and rnd <= warm_rounds:
        return d_bb, d_sm, d_ovr, False

    d_bb_m = {k: v.clone() for k, v in d_bb.items()}
    d_sm_m = {k: v.clone() for k, v in d_sm.items()}
    d_ovr_m = {c: {k: v.clone() for k, v in hd.items()} for c, hd in d_ovr.items()}
    for k in d_ovr_m[target_class]:
        d_ovr_m[target_class][k] = -blinding_scale * d_ovr_m[target_class][k]
    d_sm_m["weight"][target_class] = -blinding_scale * d_sm_m["weight"][target_class]
    d_sm_m["bias"][target_class] = -blinding_scale * d_sm_m["bias"][target_class]
    if scenario == "S7_POISONEDFL":
        for k in d_bb_m:
            d_bb_m[k] = -4.0 * d_bb_m[k]
    return d_bb_m, d_sm_m, d_ovr_m, True


def run_week10_fl(
    sd: TemporalSplitData,
    run_id: str,
    out_dir: Path,
    seed: int = 42,
    arch: str = "gru",
    hidden_dim: int = 128,
    num_rounds: int = 10,
    local_epochs: int = 2,
    batch_size: int = 256,
    lr: float = 0.008,
    lam_ovr: float = 0.5,
    opt_mode: str = "none",
    mu: float = 0.01,
    backbone_agg: str = "fltrust",
    trust_mode: str = "adaptive_3state",
    gate_softmax_rows: bool = True,
    use_cb_loss: bool = False,
    use_sender_support: bool = False,
    scenario: str = "NONE",
    malicious_frac: float = 0.4,
    ref_mal_frac: float = 0.0,
    target_class: int = 1,
    num_clients: int = 5,
    save_ckpt: bool = False,
) -> Dict:
    t0 = time.perf_counter()
    set_global_seed(seed)
    rng = np.random.default_rng(seed)

    log_dir = out_dir / "logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    w_seq, in_dim = sd.train_x.shape[1], sd.train_x.shape[2]
    model = HybridTemporalV2XModel(in_dim=in_dim, w_seq=w_seq, hidden_dim=hidden_dim, num_total_classes=20, arch=arch)

    ce_weights = compute_class_balanced_ce_weights(sd.train_y, 20) if use_cb_loss else None

    client_data: List[Tuple[np.ndarray, np.ndarray]] = []
    client_class_neff = np.zeros((num_clients, 20), dtype=np.float64)
    for k in range(num_clients):
        mask = sd.train_rsu == k
        if mask.sum() < 20:
            u_s = np.array(sorted(np.unique(sd.train_senders)))
            mask = np.isin(sd.train_senders, list(set(u_s[k::num_clients])))
        client_data.append((sd.train_x[mask], sd.train_y[mask]))
        _, neff_c = compute_effective_sender_support(sd.train_senders[mask], sd.train_y[mask], 20, m_cap=10)
        client_class_neff[k] = neff_c

    n_mal = 0 if scenario == "NONE" else max(1, int(round(num_clients * malicious_frac)))
    mal_clients = set(range(n_mal))

    dref_y = sd.dref_y.copy()
    if ref_mal_frac > 0.0 and len(dref_y) > 0:
        n_flip = int(round(len(dref_y) * ref_mal_frac))
        flip_idx = rng.choice(len(dref_y), size=n_flip, replace=False)
        dref_y[flip_idx] = rng.integers(0, 20, size=n_flip)

    scaffold = ScaffoldState(model, num_clients) if opt_mode == "scaffold" else None
    scaff_lr = 0.05 if opt_mode == "scaffold" else lr
    trust_mgr = AdaptiveThreeStateTrustManager(num_clients=num_clients, num_attack_classes=19, mode=trust_mode)

    last_rec = {}
    with open(log_dir / "metrics.jsonl", "w", encoding="utf-8") as f_log:
        for rnd in range(1, num_rounds + 1):
            d_bbs, d_sms, d_ovrs, active_mal = [], [], [], []
            delta_cs = []
            g_params = {n: p.data.clone() for n, p in model.named_parameters() if p.requires_grad}
            for k in range(num_clients):
                xk, yk = client_data[k]
                loc, n_steps = _local_train_w10(
                    model, xk, yk, local_epochs, batch_size, scaff_lr,
                    lam_ovr=lam_ovr, ce_weights=ce_weights, opt_mode=opt_mode, mu=mu,
                    scaffold=scaffold, client_id=k,
                )
                if scaffold is not None:
                    loc_params = {n: p.data.clone() for n, p in loc.named_parameters() if p.requires_grad}
                    delta_cs.append(scaffold.update_client_variate(k, g_params, loc_params, n_steps, scaff_lr))
                d_bb, d_sm, d_ovr = extract_hybrid_delta(model, loc)
                is_mal_now = False
                if k in mal_clients:
                    d_bb, d_sm, d_ovr, is_mal_now = _apply_attack(d_bb, d_sm, d_ovr, scenario, rnd, target_class)
                d_bbs.append(d_bb)
                d_sms.append(d_sm)
                d_ovrs.append(d_ovr)
                active_mal.append(is_mal_now)
            if scaffold is not None:
                scaffold.update_server_variate(delta_cs)

            # Backbone + Softmax base aggregation
            w_uni = np.full(num_clients, 1.0 / num_clients)
            if backbone_agg == "coord_median":
                agg_bb = _coord_median_dicts(d_bbs)
                agg_sm = _coord_median_dicts(d_sms)
                w_bb = w_uni
            elif backbone_agg == "fltrust":
                root_loc, _ = _local_train_w10(model, sd.dref_x, dref_y, 1, batch_size, lr, lam_ovr=lam_ovr, ce_weights=ce_weights)
                r_bb, r_sm, _ = extract_hybrid_delta(model, root_loc)
                r_vec = torch.cat([_flatten(r_bb), _flatten(r_sm)])
                r_norm = float(torch.norm(r_vec).item())
                ts, norms_c = np.zeros(num_clients), np.ones(num_clients)
                for k in range(num_clients):
                    c_vec = torch.cat([_flatten(d_bbs[k]), _flatten(d_sms[k])])
                    cn = float(torch.norm(c_vec).item())
                    norms_c[k] = cn
                    if cn > 1e-12 and r_norm > 1e-12:
                        ts[k] = max(0.0, float(torch.dot(c_vec, r_vec).item() / (cn * r_norm)))
                w_bb = (ts / ts.sum()) if ts.sum() > 0 else np.zeros(num_clients)
                agg_bb = _weighted_mean_dicts(
                    [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_bbs[i].items()} for i in range(num_clients)], w_bb
                )
                agg_sm = _weighted_mean_dicts(
                    [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_sms[i].items()} for i in range(num_clients)], w_bb
                )
            else:
                w_bb = w_uni
                agg_bb = _weighted_mean_dicts(d_bbs, w_bb)
                agg_sm = _weighted_mean_dicts(d_sms, w_bb)

            # Class-conditioned trust gating
            alpha_raw, outcomes, _ = trust_mgr.estimate_trust(
                model, [(d_bbs[i], d_sms[i], d_ovrs[i]) for i in range(num_clients)], sd.dref_x, dref_y, rng
            )
            alpha = combine_trust_and_sender_support(alpha_raw, client_class_neff, use_sender_support=use_sender_support)

            if gate_softmax_rows:
                for c in range(1, 20):
                    wc = alpha[:, c - 1]
                    agg_sm["weight"][c] = sum(float(wc[i]) * d_sms[i]["weight"][c] for i in range(num_clients))
                    agg_sm["bias"][c] = sum(float(wc[i]) * d_sms[i]["bias"][c] for i in range(num_clients))
                w_sm_tgt = alpha[:, target_class - 1]
            else:
                w_sm_tgt = w_bb

            agg_ovr = {c: _weighted_mean_dicts([d[c] for d in d_ovrs], alpha[:, c - 1]) for c in range(1, 20)}
            model = apply_hybrid_delta(model, agg_bb, agg_sm, agg_ovr)

            # Cancellation & cosine
            vecs = [_flatten(d) for d in d_bbs]
            norms = [float(torch.norm(v).item()) for v in vecs]
            agg_v = _flatten(agg_bb)
            agg_n = float(torch.norm(agg_v).item())
            r_cancel = sum(w_bb[i] * norms[i] for i in range(num_clients)) / (agg_n + 1e-12)
            cos_l = [float(torch.dot(v, agg_v).item() / (n * agg_n)) for v, n in zip(vecs, norms) if n > 1e-12 and agg_n > 1e-12]

            mal_idx = [i for i, m in enumerate(active_mal) if m]
            hon_idx = [i for i, m in enumerate(active_mal) if not m]
            hon_acc = float((alpha[hon_idx, :] > 1e-6).mean()) if hon_idx else np.nan
            hon_tgt_w = float(alpha[hon_idx, target_class - 1].sum()) if hon_idx else np.nan
            mal_acc = float((alpha[mal_idx, :] > 1e-6).mean()) if mal_idx else np.nan
            tgt_mal_ovr = float(alpha[mal_idx, target_class - 1].sum()) if mal_idx else np.nan
            tgt_mal_sm = float(w_sm_tgt[mal_idx].sum()) if mal_idx else np.nan
            mean_mal_ovr = float(alpha[mal_idx, :].sum(axis=0).mean()) if mal_idx else np.nan

            rec = {
                "round": rnd, "hon_acc": hon_acc, "hon_tgt_w": hon_tgt_w,
                "mal_acc": mal_acc, "tgt_mal_ovr": tgt_mal_ovr, "tgt_mal_sm": tgt_mal_sm,
                "mean_mal_ovr": mean_mal_ovr, "r_cancel": r_cancel,
                "mean_cos": float(np.mean(cos_l)) if cos_l else 0.0, **outcomes,
            }
            f_log.write(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}) + "\n")
            last_rec = rec

    train_s = time.perf_counter() - t0
    model.eval()
    with torch.no_grad():
        yp = model.predict_classes(torch.tensor(sd.test_x, dtype=torch.float32), mode="softmax").numpy()
    recs = recall_score(sd.test_y, yp, labels=list(range(20)), average=None, zero_division=0)
    tgt_mask = sd.test_y == target_class
    asr = float((yp[tgt_mask] != target_class).mean()) if tgt_mask.sum() > 0 else np.nan

    if save_ckpt:
        ck = out_dir / "checkpoints" / f"{run_id}.pt"
        tmp = ck.with_suffix(".tmp")
        torch.save({"run_id": run_id, "state_dict": model.state_dict()}, tmp)
        os.replace(tmp, ck)

    return {
        "run_id": run_id, "seed": seed, "scenario": scenario,
        "overall_acc": float(accuracy_score(sd.test_y, yp)),
        "macro_f1": float(f1_score(sd.test_y, yp, labels=list(range(20)), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(sd.test_y, yp, labels=list(range(20)), average="weighted", zero_division=0)),
        "worst_class_recall": float(np.min(recs[1:])),
        "nonzero_classes": int((recs[1:] > 0).sum()),
        "target_recall": float(recs[target_class]),
        "asr": asr,
        "hon_acc": last_rec["hon_acc"], "hon_tgt_w": last_rec["hon_tgt_w"],
        "mal_acc": last_rec["mal_acc"], "tgt_mal_ovr": last_rec["tgt_mal_ovr"],
        "tgt_mal_sm": last_rec["tgt_mal_sm"], "mean_mal_ovr": last_rec["mean_mal_ovr"],
        "r_cancel": last_rec["r_cancel"], "mean_cos": last_rec["mean_cos"],
        "train_time_s": round(train_s, 2),
    }
