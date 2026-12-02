"""Week 11 FL Engine: Validation Selection, Partial Participation, Dirichlet Non-IID, Stress & Scalability."""

import json
import os
import time
import tracemalloc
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
from optimization.noniid_opt import fedprox_penalty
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


def _partition_clients(
    sd: TemporalSplitData, num_clients: int, dirichlet_alpha: Optional[float], rng: np.random.Generator
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Sender-disjoint client partitioning: spatial RSU fallback or Dirichlet(alpha) skew over senders."""
    client_data: List[Tuple[np.ndarray, np.ndarray]] = []
    client_neff = np.zeros((num_clients, 20), dtype=np.float64)
    u_senders = np.array(sorted(np.unique(sd.train_senders)))

    if dirichlet_alpha is not None:
        # Assign each sender to a client via Dirichlet class-skewed probabilities
        sender_buckets = [[] for _ in range(num_clients)]
        sender_cls = {}
        for s in u_senders:
            ys = sd.train_y[sd.train_senders == s]
            vals, cnts = np.unique(ys, return_counts=True)
            sender_cls[s] = int(vals[np.argmax(cnts)])
        for c in range(20):
            c_senders = [s for s in u_senders if sender_cls[s] == c]
            if not c_senders:
                continue
            rng.shuffle(c_senders)
            probs = rng.dirichlet(np.full(num_clients, dirichlet_alpha))
            counts = rng.multinomial(len(c_senders), probs)
            idx = 0
            for k in range(num_clients):
                sender_buckets[k].extend(c_senders[idx:idx + counts[k]])
                idx += counts[k]
        for k in range(num_clients):
            if not sender_buckets[k]:
                sender_buckets[k].append(int(u_senders[k % len(u_senders)]))
            mask = np.isin(sd.train_senders, sender_buckets[k])
            client_data.append((sd.train_x[mask], sd.train_y[mask]))
            _, neff_c = compute_effective_sender_support(sd.train_senders[mask], sd.train_y[mask], 20, m_cap=10)
            client_neff[k] = neff_c
        return client_data, client_neff

    for k in range(num_clients):
        mask = (sd.train_rsu == k) if num_clients == 5 else np.zeros(len(sd.train_y), dtype=bool)
        if mask.sum() < 20:
            mask = np.isin(sd.train_senders, list(set(u_senders[k::num_clients])))
        client_data.append((sd.train_x[mask], sd.train_y[mask]))
        _, neff_c = compute_effective_sender_support(sd.train_senders[mask], sd.train_y[mask], 20, m_cap=10)
        client_neff[k] = neff_c
    return client_data, client_neff


def _local_train(
    base_model: HybridTemporalV2XModel,
    x: np.ndarray,
    y: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    lam_ovr: float,
    ce_weights: Optional[torch.Tensor],
    opt_mode: str,
    mu: float,
) -> HybridTemporalV2XModel:
    local = clone_hybrid_model(base_model)
    if len(x) == 0:
        return local
    g_params = {n: p.data.clone() for n, p in base_model.named_parameters() if p.requires_grad}
    local.train()
    opt = torch.optim.Adam(local.parameters(), lr=lr)
    loader = DataLoader(
        TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.long)),
        batch_size=batch_size, shuffle=True,
    )
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            out = local.forward_all(xb)
            loss, _, _ = compute_hybrid_loss(out, yb, lam_ovr=lam_ovr, ce_weights=ce_weights, model=local)
            if opt_mode == "fedprox" and mu > 0.0:
                loss = loss + fedprox_penalty(local, g_params, mu)
            loss.backward()
            opt.step()
    return local


def _apply_stress_attack(
    d_bb: Dict[str, torch.Tensor],
    d_sm: Dict[str, torch.Tensor],
    d_ovr: Dict[int, Dict[str, torch.Tensor]],
    scenario: str,
    rnd: int,
    mal_rank: int,
    target_classes: List[int],
    warm_rounds: int = 2,
    blinding_scale: float = 5.0,
    intermittent: bool = False,
    role_split: bool = False,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], bool]:
    if scenario == "NONE":
        return d_bb, d_sm, d_ovr, False
    if scenario in ("S3_TF_REPUTATION", "S6_COMBINED") and rnd <= warm_rounds:
        return d_bb, d_sm, d_ovr, False
    if intermittent and (rnd % 2 == 1):
        return d_bb, d_sm, d_ovr, False

    d_bb_m = {k: v.clone() for k, v in d_bb.items()}
    d_sm_m = {k: v.clone() for k, v in d_sm.items()}
    d_ovr_m = {c: {k: v.clone() for k, v in hd.items()} for c, hd in d_ovr.items()}

    tgts = [target_classes[mal_rank % len(target_classes)]] if role_split else target_classes
    for tc in tgts:
        for k in d_ovr_m[tc]:
            d_ovr_m[tc][k] = -blinding_scale * d_ovr_m[tc][k]
        d_sm_m["weight"][tc] = -blinding_scale * d_sm_m["weight"][tc]
        d_sm_m["bias"][tc] = -blinding_scale * d_sm_m["bias"][tc]
    if scenario == "S7_POISONEDFL":
        for k in d_bb_m:
            d_bb_m[k] = -4.0 * d_bb_m[k]
    return d_bb_m, d_sm_m, d_ovr_m, True


def run_week11_fl(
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
    opt_mode: str = "fedprox",
    mu: float = 0.01,
    backbone_agg: str = "fltrust",
    trust_mode: str = "adaptive_3state",
    gate_softmax_rows: bool = True,
    use_cb_loss: bool = True,
    use_sender_support: bool = True,
    num_clients: int = 5,
    participation_rate: float = 1.0,
    dirichlet_alpha: Optional[float] = None,
    scenario: str = "NONE",
    malicious_frac: float = 0.4,
    ref_mal_frac: float = 0.0,
    target_classes: Optional[List[int]] = None,
    warm_rounds: int = 2,
    blinding_scale: float = 5.0,
    intermittent: bool = False,
    role_split: bool = False,
    val_select: bool = True,
    save_ckpt: bool = False,
) -> Dict:
    tracemalloc.start()
    t_total = time.perf_counter()
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    if target_classes is None:
        target_classes = [1]
    primary_tgt = target_classes[0]

    log_dir = out_dir / "logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)

    w_seq, in_dim = sd.train_x.shape[1], sd.train_x.shape[2]
    model = HybridTemporalV2XModel(in_dim=in_dim, w_seq=w_seq, hidden_dim=hidden_dim, num_total_classes=20, arch=arch)
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    ce_weights = compute_class_balanced_ce_weights(sd.train_y, 20) if use_cb_loss else None
    client_data, client_neff = _partition_clients(sd, num_clients, dirichlet_alpha, rng)

    n_mal = 0 if scenario == "NONE" else min(num_clients, max(1, int(round(num_clients * malicious_frac))))
    mal_clients = set(range(n_mal))

    dref_y = sd.dref_y.copy()
    if ref_mal_frac > 0.0 and len(dref_y) > 0:
        n_flip = int(round(len(dref_y) * ref_mal_frac))
        flip_idx = rng.choice(len(dref_y), size=n_flip, replace=False)
        dref_y[flip_idx] = rng.integers(0, 20, size=n_flip)

    trust_mgr = AdaptiveThreeStateTrustManager(num_clients=num_clients, num_attack_classes=19, mode=trust_mode)
    best_val_f1, best_state = -1.0, {k: v.clone() for k, v in model.state_dict().items()}
    client_time_tot, agg_time_tot, trust_time_tot = 0.0, 0.0, 0.0
    last_rec = {}

    with open(log_dir / "metrics.jsonl", "w", encoding="utf-8") as f_log:
        for rnd in range(1, num_rounds + 1):
            n_part = max(1, int(round(num_clients * participation_rate)))
            part_ids = sorted(rng.choice(num_clients, size=n_part, replace=False).tolist()) if n_part < num_clients else list(range(num_clients))

            tc0 = time.perf_counter()
            d_bbs, d_sms, d_ovrs, active_mal = [], [], [], []
            for k in part_ids:
                xk, yk = client_data[k]
                loc = _local_train(model, xk, yk, local_epochs, batch_size, lr, lam_ovr, ce_weights, opt_mode, mu)
                d_bb, d_sm, d_ovr = extract_hybrid_delta(model, loc)
                is_mal = False
                if k in mal_clients:
                    d_bb, d_sm, d_ovr, is_mal = _apply_stress_attack(
                        d_bb, d_sm, d_ovr, scenario, rnd, k, target_classes,
                        warm_rounds=warm_rounds, blinding_scale=blinding_scale,
                        intermittent=intermittent, role_split=role_split,
                    )
                d_bbs.append(d_bb)
                d_sms.append(d_sm)
                d_ovrs.append(d_ovr)
                active_mal.append(is_mal)
            client_time_tot += time.perf_counter() - tc0

            ta0 = time.perf_counter()
            w_uni = np.full(n_part, 1.0 / n_part)
            if backbone_agg == "fltrust":
                root_loc = _local_train(model, sd.dref_x, dref_y, 1, batch_size, lr, lam_ovr, ce_weights, "none", 0.0)
                r_bb, r_sm, _ = extract_hybrid_delta(model, root_loc)
                r_vec = torch.cat([_flatten(r_bb), _flatten(r_sm)])
                r_norm = float(torch.norm(r_vec).item())
                ts, norms_c = np.zeros(n_part), np.ones(n_part)
                for idx_k in range(n_part):
                    c_vec = torch.cat([_flatten(d_bbs[idx_k]), _flatten(d_sms[idx_k])])
                    cn = float(torch.norm(c_vec).item())
                    norms_c[idx_k] = cn
                    if cn > 1e-12 and r_norm > 1e-12:
                        ts[idx_k] = max(0.0, float(torch.dot(c_vec, r_vec).item() / (cn * r_norm)))
                w_bb = (ts / ts.sum()) if ts.sum() > 0 else np.zeros(n_part)
                agg_bb = _weighted_mean_dicts(
                    [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_bbs[i].items()} for i in range(n_part)], w_bb
                )
                agg_sm = _weighted_mean_dicts(
                    [{kk: vv * (r_norm / max(1e-12, norms_c[i])) for kk, vv in d_sms[i].items()} for i in range(n_part)], w_bb
                )
            else:
                w_bb = w_uni
                agg_bb = _weighted_mean_dicts(d_bbs, w_bb)
                agg_sm = _weighted_mean_dicts(d_sms, w_bb)

            tt0 = time.perf_counter()
            trust_mgr_sub = AdaptiveThreeStateTrustManager(num_clients=n_part, num_attack_classes=19, mode=trust_mode)
            trust_mgr_sub.ema_scores = trust_mgr.ema_scores[part_ids]
            trust_mgr_sub.round_idx = trust_mgr.round_idx
            alpha_raw, outcomes, _ = trust_mgr_sub.estimate_trust(
                model, [(d_bbs[i], d_sms[i], d_ovrs[i]) for i in range(n_part)], sd.dref_x, dref_y, rng
            )
            trust_mgr.ema_scores[part_ids] = trust_mgr_sub.ema_scores
            trust_mgr.round_idx = trust_mgr_sub.round_idx
            trust_time_tot += time.perf_counter() - tt0

            alpha = combine_trust_and_sender_support(alpha_raw, client_neff[part_ids], use_sender_support=use_sender_support)
            if gate_softmax_rows:
                for c in range(1, 20):
                    wc = alpha[:, c - 1]
                    agg_sm["weight"][c] = sum(float(wc[i]) * d_sms[i]["weight"][c] for i in range(n_part))
                    agg_sm["bias"][c] = sum(float(wc[i]) * d_sms[i]["bias"][c] for i in range(n_part))
                w_sm_tgt = alpha[:, primary_tgt - 1]
            else:
                w_sm_tgt = w_bb
            agg_ovr = {c: _weighted_mean_dicts([d[c] for d in d_ovrs], alpha[:, c - 1]) for c in range(1, 20)}
            model = apply_hybrid_delta(model, agg_bb, agg_sm, agg_ovr)
            agg_time_tot += time.perf_counter() - ta0

            # Validation-only checkpoint selection on D_ref
            model.eval()
            with torch.no_grad():
                vp = model.predict_classes(torch.tensor(sd.dref_x, dtype=torch.float32)).numpy()
            val_f1 = float(f1_score(sd.dref_y, vp, labels=list(range(20)), average="macro", zero_division=0))
            if val_select and val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            vecs = [_flatten(d) for d in d_bbs]
            norms = [float(torch.norm(v).item()) for v in vecs]
            agg_n = float(torch.norm(_flatten(agg_bb)).item())
            r_cancel = sum(w_bb[i] * norms[i] for i in range(n_part)) / (agg_n + 1e-12)

            mal_idx = [i for i, m in enumerate(active_mal) if m]
            hon_idx = [i for i, m in enumerate(active_mal) if not m]
            hon_acc = float((alpha[hon_idx, :] > 1e-6).mean()) if hon_idx else np.nan
            hon_tgt_w = float(alpha[hon_idx, primary_tgt - 1].sum()) if hon_idx else np.nan
            mal_acc = float((alpha[mal_idx, :] > 1e-6).mean()) if mal_idx else np.nan
            tgt_mal_sm = float(w_sm_tgt[mal_idx].sum()) if mal_idx else np.nan

            # Calibration ECE: |mean_trust_i - honesty_i| across participating clients
            honesty = np.array([0.0 if m else 1.0 for m in active_mal])
            mean_trust = alpha.mean(axis=1) * n_part
            trust_ece = float(np.mean(np.abs(np.clip(mean_trust, 0.0, 1.0) - honesty)))

            rec = {
                "round": rnd, "val_macro_f1": val_f1, "hon_acc": hon_acc, "hon_tgt_w": hon_tgt_w,
                "mal_acc": mal_acc, "tgt_mal_sm": tgt_mal_sm, "r_cancel": r_cancel, "trust_ece": trust_ece,
                **outcomes,
            }
            f_log.write(json.dumps({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in rec.items()}) + "\n")
            last_rec = rec

    if val_select:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        yp = model.predict_classes(torch.tensor(sd.test_x, dtype=torch.float32)).numpy()
    recs = recall_score(sd.test_y, yp, labels=list(range(20)), average=None, zero_division=0)
    tgt_mask = sd.test_y == primary_tgt
    asr = float((yp[tgt_mask] != primary_tgt).mean()) if tgt_mask.sum() > 0 else np.nan
    _, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ckpt_bytes = 0
    if save_ckpt:
        ck = out_dir / "checkpoints" / f"{run_id}.pt"
        ck.parent.mkdir(parents=True, exist_ok=True)
        tmp = ck.with_suffix(".tmp")
        torch.save({"run_id": run_id, "state_dict": model.state_dict()}, tmp)
        os.replace(tmp, ck)
        ckpt_bytes = ck.stat().st_size

    return {
        "run_id": run_id, "seed": seed, "scenario": scenario, "num_rounds": num_rounds,
        "num_clients": num_clients, "participation_rate": participation_rate,
        "overall_acc": float(accuracy_score(sd.test_y, yp)),
        "macro_f1": float(f1_score(sd.test_y, yp, labels=list(range(20)), average="macro", zero_division=0)),
        "worst_class_recall": float(np.min(recs[1:])),
        "nonzero_classes": int((recs[1:] > 0).sum()),
        "asr": asr, "hon_acc": last_rec["hon_acc"], "hon_tgt_w": last_rec["hon_tgt_w"],
        "mal_acc": last_rec["mal_acc"], "tgt_mal_sm": last_rec["tgt_mal_sm"],
        "r_cancel": last_rec["r_cancel"], "trust_ece": last_rec["trust_ece"],
        "accept_cnt": last_rec["ACCEPT"], "downweight_cnt": last_rec["DOWNWEIGHT"],
        "reject_cnt": last_rec["REJECT"], "insuff_cnt": last_rec["INSUFFICIENT"],
        "total_time_s": round(time.perf_counter() - t_total, 2),
        "client_time_s": round(client_time_tot, 2),
        "agg_time_s": round(agg_time_tot, 2),
        "trust_time_s": round(trust_time_tot, 2),
        "comm_bytes_round": int(2 * num_clients * participation_rate * param_bytes),
        "model_bytes": int(param_bytes), "ckpt_bytes": int(ckpt_bytes),
        "peak_rss_mb": round(peak_mem / (1024 * 1024), 2),
    }
