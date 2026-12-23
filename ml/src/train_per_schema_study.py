#!/usr/bin/env python3
"""
Phase 2 & Phase 3 Trainer:
  - Phase 2.2 (Section A): Trains FRESH per-schema CounterfactualCostNet models on N_train in {20, 50, 100, 200, 400, 800}
    across both template_split and filter_split for all 4 held-out schemas (48 models).
  - Phase 2.4 (Cold-Start Cost): Benchmarks GPU vs CPU N=500 feature collation, 30-epoch training,
    DomHead Platt calibration, and SafeGate threshold tuning.
  - Phase 3.1 (Section B): Fine-tunes from zero-shot weights (counterfactual_weights_platt.json) on
    N_fine in {5, 10, 25, 50, 100, 200} across both splits & 4 schemas (48 models).
"""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from calibrate_dom_head import load_net_from_weights
from model import CF_EDGE_FEAT_DIM, CF_NODE_FEAT_DIM, CounterfactualCostNet, export_counterfactual_weights
from train_counterfactual import (
    collate_disjoint_batch,
    compute_batch_loss,
    fit_sngp_prototypes,
    load_real_counterfactuals,
)

FRESH_BUDGETS = [20, 50, 100, 200, 400, 500, 800]
FINETUNE_BUDGETS = [5, 10, 25, 50, 100, 200]
ADAPTER_BUDGETS = [5, 10, 25, 50, 100, 200, 500]


def parse_groups(raw_groups: List[Dict[str, Any]], max_traces: int) -> List[Dict[str, Any]]:
    """Slices raw queryGroups cleanly to at most `max_traces` executed plan traces without peeking past budget."""
    out: List[Dict[str, Any]] = []
    seen_traces = 0
    for q in raw_groups:
        if seen_traces >= max_traces:
            break
        nf = np.array(q["nodeFeats"], dtype=np.float32)
        ef = np.array(q["edgeFeats"], dtype=np.float32)
        if len(nf) == 0 or len(ef) == 0 or len(q["plans"]) == 0:
            continue
        rem = max_traces - seen_traces
        kept_raw_plans = q["plans"][:rem]
        kept_cnt = len(kept_raw_plans)
        seen_traces += kept_cnt

        b_ms = [float(x) for x in q["baseScaleMs"]]
        plans = []
        for p in kept_raw_plans:
            m_idx = p["modeIdx"]
            spec_scales = [b_ms[ei] for ei, m in enumerate(m_idx) if m == 3]
            max_spec = max(spec_scales) if spec_scales else 1.0
            cw_arr = [
                (1.0 if b_ms[ei] >= max_spec * 0.85 else 0.15) if m == 3 else 1.0
                for ei, m in enumerate(m_idx)
            ]
            plans.append({
                "mode_idx": m_idx,
                "parent_ctx": p["parentCtxIdx"],
                "crit_w": cw_arr,
                "real_ms": float(p["realMs"]),
                "real_bytes": float(p["realBytes"]),
                "sched_ms": float(p["schedBaseMs"]),
                "sched_bytes": float(p["schedBaseBytes"]),
            })

        cf_pairs = [
            [
                int(c["edgeIdx"]),
                int(c["parentCtx"]),
                int(c["modeA"]),
                int(c["modeB"]),
                float(c["deltaResMs"]) / max(1.0, float(q["baseScaleMs"][c["edgeIdx"]])),
                float(c["deltaResBytes"]) / max(512.0, float(q["baseScaleBytes"][c["edgeIdx"]])),
            ]
            for c in q["cfPairs"]
            if int(c["planA"]) < kept_cnt and int(c["planB"]) < kept_cnt
        ]

        # Reconstruct live dominance labels strictly from kept plans vs greedy or first plan
        E_q = len(ef)
        gT = float(q["greedyRealMs"]) if q["greedyRealMs"] > 0 else plans[0]["real_ms"]
        gB = float(q["greedyRealBytes"]) if q["greedyRealBytes"] > 0 else plans[0]["real_bytes"]
        gm = q["greedyModes"]
        gp = sum(1 for m in gm if m == 0) / max(1, E_q)
        gs = sum(1 for m in gm if m == 3) / max(1, E_q)
        dom_pairs = []
        for p in plans:
            lT, lB = max(0.1, p["sched_ms"]), max(64.0, p["sched_bytes"])
            lp = sum(1 for m in p["mode_idx"] if m == 0) / max(1, E_q)
            ls = sum(1 for m in p["mode_idx"] if m == 3) / max(1, E_q)
            sd = 1.0 if (p["real_ms"] < gT and p["real_bytes"] < gB) else 0.0
            dom_pairs.append((
                [
                    min(3.0, lT / max(0.1, gT)),
                    min(4.0, lB / max(64.0, gB)),
                    max(-1.0, min(1.0, (gT - lT) / max(0.1, gT))),
                    max(-2.0, min(1.0, (gB - lB) / max(64.0, gB))),
                    0.12, lp, ls, gp, gs, min(1.0, E_q / 8.0),
                ],
                sd,
            ))

        base_rows_clean = np.array(
            [0.0 if abs(float(x) + 2.0) < 1e-5 else float(x) for x in q["nodeCardTargets"]],
            dtype=np.float32,
        )
        base_width_clean = np.array(
            [0.0 if abs(float(x) + 1.5) < 1e-5 else float(x) for x in q["nodeWidthTargets"]],
            dtype=np.float32,
        )

        out.append({
            "schema_id": q["schemaId"],
            "node_feats": nf,
            "edge_feats": ef,
            "edge_pairs": q["edgePairs"],
            "same_store_pairs": q["sameStorePairs"],
            "base_scale_ms": b_ms,
            "base_scale_bytes": [float(x) for x in q["baseScaleBytes"]],
            "node_card_targets": base_rows_clean,
            "node_width_targets": base_width_clean,
            "greedy_modes": gm,
            "greedy_real_ms": gT,
            "greedy_real_bytes": gB,
            "plans": plans,
            "cf_pairs": cf_pairs,
            "dom_pairs": dom_pairs,
        })
    return out


def compute_pareto_batch_loss(
    net: CounterfactualCostNet,
    b: Dict[str, Any],
    device: torch.device,
    include_dom_loss: bool = True,
) -> torch.Tensor:
    """
    Computes multi-objective Pareto-preserving counterfactual + multi-lambda ranking loss
    (evaluating ranking margins across latency-first 1e-6, balanced 5e-5, and I/O-sensitive 1e-3).
    """
    hn, he, cw = net.encode_graph(b["nf"], b["ef"], b["ep"], b["sp"])

    c_pred, c_lv = cw[:, 0], torch.clamp(cw[:, 1], -4.0, 3.0)
    w_pred, w_lv = cw[:, 2], torch.clamp(cw[:, 3], -4.0, 3.0)
    loss_cw = (
        F.smooth_l1_loss(c_pred, b["c_targ"])
        + F.smooth_l1_loss(w_pred, b["w_targ"])
        + 0.15 * torch.mean(0.5 * torch.exp(-c_lv) * (c_pred - b["c_targ"]) ** 2 + 0.5 * c_lv)
        + 0.15 * torch.mean(0.5 * torch.exp(-w_lv) * (w_pred - b["w_targ"]) ** 2 + 0.5 * w_lv)
    )

    loss_cf = torch.tensor(0.0, device=device)
    if "cf_e" in b:
        oa = net.forward_context_tuples(hn, he, b["ep"], b["cf_e"], b["cf_p"], b["cf_ma"])
        ob = net.forward_context_tuples(hn, he, b["ep"], b["cf_e"], b["cf_p"], b["cf_mb"])
        drt = (0.05 * ob[:, 0] + 0.95 * torch.clamp(ob[:, 0], -0.35, 0.75)) - (
            0.05 * oa[:, 0] + 0.95 * torch.clamp(oa[:, 0], -0.35, 0.75)
        )
        drb = (0.05 * ob[:, 1] + 0.95 * torch.clamp(ob[:, 1], -0.85, 2.0)) - (
            0.05 * oa[:, 1] + 0.95 * torch.clamp(oa[:, 1], -0.85, 2.0)
        )
        loss_cf = F.smooth_l1_loss(drt, b["cf_dt"]) + F.smooth_l1_loss(drb, b["cf_db"])

    loss_plan = torch.tensor(0.0, device=device)
    loss_rank = torch.tensor(0.0, device=device)
    loss_reg = torch.tensor(0.0, device=device)
    if "pt_e" in b:
        P = b["P"]
        po = net.forward_context_tuples(hn, he, b["ep"], b["pt_e"], b["pt_pctx"], b["pt_m"])
        rt_raw = 0.05 * po[:, 0] + 0.95 * torch.clamp(po[:, 0], -0.35, 0.75)
        rb_raw = 0.05 * po[:, 1] + 0.95 * torch.clamp(po[:, 1], -0.85, 2.0)
        loss_reg = 0.75 * torch.mean(rt_raw ** 2) + 0.25 * torch.mean(rb_raw ** 2)
        rt = rt_raw * b["pt_bms"]
        rb = rb_raw * b["pt_bb"]

        res_t = torch.zeros(P, device=device, dtype=torch.float32)
        res_b = torch.zeros(P, device=device, dtype=torch.float32)
        res_t.index_add_(0, b["pt_pid"], rt)
        res_b.index_add_(0, b["pt_pid"], rb)

        pred_t = torch.clamp(b["sched_ms"] + res_t, min=0.2)
        pred_b = torch.clamp(b["sched_b"] + res_b, min=64.0)

        sc_t = torch.clamp(b["real_ms"], min=5.0)
        sc_b = torch.clamp(b["real_b"], min=1024.0)
        loss_plan = (
            F.smooth_l1_loss((pred_t - b["real_ms"]) / sc_t, torch.zeros_like(pred_t))
            + F.smooth_l1_loss((pred_b - b["real_b"]) / sc_b, torch.zeros_like(pred_b))
        )

        if "ri" in b:
            ri, rj = b["ri"], b["rj"]
            # Multi-lambda Pareto ranking across 1e-6 (latency), 5e-5 (balanced), and 1e-3 (I/O)
            rank_terms = []
            for rlam in (1e-6, 5e-5, 1e-3):
                j_true = b["real_ms"] + rlam * b["real_b"]
                j_pred = pred_t + rlam * pred_b
                true_better = j_true[ri] < j_true[rj]
                margin_sc = torch.clamp(torch.maximum(j_true[ri], j_true[rj]), min=5.0)
                if true_better.any():
                    diff = (j_pred[ri[true_better]] - j_pred[rj[true_better]]) / margin_sc[true_better]
                    rank_terms.append(F.relu(diff + 0.04).mean())
                rev_better = j_true[rj] < j_true[ri]
                if rev_better.any():
                    diff_rev = (j_pred[rj[rev_better]] - j_pred[ri[rev_better]]) / margin_sc[rev_better]
                    rank_terms.append(F.relu(diff_rev + 0.04).mean())
            if rank_terms:
                loss_rank = sum(rank_terms) / len(rank_terms)

    loss_dom = torch.tensor(0.0, device=device)
    if include_dom_loss and "dom_f" in b:
        df, dy = b["dom_f"], b["dom_y"]
        if df.size(0) >= 8:
            ood = df[: df.size(0) // 4].clone()
            ood[:, 4] = torch.rand_like(ood[:, 4]) * 1.4 + 0.75
            df = torch.cat([df, ood], dim=0)
            dy = torch.cat([dy, torch.zeros(len(ood), dtype=torch.float32, device=device)], dim=0)
        n_pos = max(1.0, float(dy.sum().item()))
        n_neg = max(1.0, float(len(dy) - n_pos))
        pw = torch.tensor([min(4.0, max(1.0, n_neg / n_pos))], device=device)
        loss_dom = F.binary_cross_entropy_with_logits(net.forward_dominance(df), dy, pos_weight=pw)

    return 0.5 * loss_cw + 1.1 * loss_cf + 1.2 * loss_plan + 1.5 * loss_rank + 0.5 * loss_dom + loss_reg


def calibrate_live_dom_and_platt(
    net: CounterfactualCostNet,
    data: List[Dict[str, Any]],
    device: torch.device,
) -> Tuple[float, float, float]:
    """Updates dom_head on live predicted-vs-greedy features and returns Platt (a, b) + calibrated thresh quantile."""
    live_f, live_y = [], []
    net.eval()
    with torch.no_grad():
        for tr in data:
            nf_t = torch.tensor(tr["node_feats"], dtype=torch.float32, device=device)
            ef_t = torch.tensor(tr["edge_feats"], dtype=torch.float32, device=device)
            ep_t = torch.tensor(tr["edge_pairs"], dtype=torch.long, device=device)
            sp_t = (
                torch.tensor(tr["same_store_pairs"], dtype=torch.long, device=device)
                if tr["same_store_pairs"]
                else torch.zeros((0, 2), dtype=torch.long, device=device)
            )
            hn, he, _ = net.encode_graph(nf_t, ef_t, ep_t, sp_t)
            E = len(ef_t)
            P = len(tr["plans"])
            pm = torch.tensor([p["mode_idx"] for p in tr["plans"]], dtype=torch.long, device=device)
            pc = torch.tensor([p["parent_ctx"] for p in tr["plans"]], dtype=torch.long, device=device)
            eg = torch.arange(E, dtype=torch.long, device=device).unsqueeze(0).expand(P, E)
            fo = net.forward_context_tuples(hn, he, ep_t, eg.reshape(-1), pc.reshape(-1), pm.reshape(-1)).view(P, E, 3)
            rt = torch.clamp(fo[:, :, 0], -0.35, 0.75) * torch.tensor(tr["base_scale_ms"], dtype=torch.float32, device=device).unsqueeze(0)
            rb = torch.clamp(fo[:, :, 1], -0.85, 2.0) * torch.tensor(tr["base_scale_bytes"], dtype=torch.float32, device=device).unsqueeze(0)
            p_ms = torch.clamp(torch.tensor([p["sched_ms"] for p in tr["plans"]], dtype=torch.float32, device=device) + rt.sum(dim=1), min=0.2)
            p_b = torch.clamp(torch.tensor([p["sched_bytes"] for p in tr["plans"]], dtype=torch.float32, device=device) + rb.sum(dim=1), min=64.0)

            gT, gB = max(0.1, tr["greedy_real_ms"]), max(64.0, tr["greedy_real_bytes"])
            gp = sum(1 for m in tr["greedy_modes"] if m == 0) / max(1, E)
            gs = sum(1 for m in tr["greedy_modes"] if m == 3) / max(1, E)
            for pi, p in enumerate(tr["plans"]):
                lT, lB = max(0.1, float(p_ms[pi].item())), max(64.0, float(p_b[pi].item()))
                lp = sum(1 for m in p["mode_idx"] if m == 0) / max(1, E)
                ls = sum(1 for m in p["mode_idx"] if m == 3) / max(1, E)
                strict_w = p["real_ms"] < gT * 0.99 and p["real_bytes"] < gB * 0.99
                one10_w = (p["real_ms"] <= gT * 0.90 and p["real_bytes"] <= gB * 1.02) or (
                    p["real_bytes"] <= gB * 0.90 and p["real_ms"] <= gT * 1.02
                )
                live_f.append([
                    min(3.0, lT / gT), min(4.0, lB / gB),
                    max(-1.0, min(1.0, (gT - lT) / gT)), max(-2.0, min(1.0, (gB - lB) / gB)),
                    0.12, lp, ls, gp, gs, min(1.0, E / 8.0),
                ])
                live_y.append(1.0 if (strict_w or one10_w) else 0.0)

    if len(live_f) >= 6:
        net.train()
        dom_opt = torch.optim.AdamW(list(net.dom_head1.parameters()) + list(net.dom_head2.parameters()), lr=3e-3)
        dft = torch.tensor(live_f, dtype=torch.float32, device=device)
        dyt = torch.tensor(live_y, dtype=torch.float32, device=device)
        for _ in range(35):
            dom_opt.zero_grad()
            ood = dft[: max(2, len(dft) // 4)].clone()
            ood[:, 4] = torch.rand_like(ood[:, 4]) * 1.4 + 0.75
            comb_y = torch.cat([dyt, torch.zeros(len(ood), device=device)], dim=0)
            n_p = max(1.0, float(comb_y.sum().item()))
            n_n = max(1.0, float(len(comb_y) - n_p))
            pw_live = torch.tensor([min(4.0, max(1.0, n_n / n_p))], device=device)
            loss_d = F.binary_cross_entropy_with_logits(
                net.forward_dominance(torch.cat([dft, ood], dim=0)),
                comb_y,
                pos_weight=pw_live,
            )
            loss_d.backward()
            dom_opt.step()

    net.eval()
    platt_a, platt_b = 1.0, 0.0
    if len(live_y) >= 12 and len(set(live_y)) > 1:
        with torch.no_grad():
            logits = torch.clamp(net.forward_dominance(torch.tensor(live_f, dtype=torch.float32, device=device)), -12.0, 12.0).cpu().numpy()
        lr_cal = LogisticRegression(C=5.0)
        lr_cal.fit(logits.reshape(-1, 1), np.array(live_y, dtype=np.int32))
        platt_a = float(lr_cal.coef_[0, 0])
        platt_b = float(lr_cal.intercept_[0])
        with torch.no_grad():
            net.dom_head2.weight.mul_(platt_a)
            net.dom_head2.bias.mul_(platt_a).add_(platt_b)
    return platt_a, platt_b, float(len(live_f))


def train_single_budget(
    data: List[Dict[str, Any]],
    init_weights: Dict[str, Any] | None,
    epochs: int,
    lr: float,
    device: torch.device,
    seed: int = 42,
    replay_data: List[Dict[str, Any]] | None = None,
    mode: str | None = None,
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_mode = mode if mode is not None else ("finetune" if init_weights is not None else "fresh")
    is_finetune = train_mode == "finetune"
    is_adapter = train_mode == "adapter"

    t_start = time.perf_counter()
    if init_weights is not None:
        net = load_net_from_weights(init_weights, use_adapter=is_adapter).to(device)
    else:
        net = CounterfactualCostNet(CF_NODE_FEAT_DIM, CF_EDGE_FEAT_DIM, 24).to(device)

    # Hold out 20% internal validation split on larger budgets to stop before template memorization
    if len(data) >= 10:
        n_val = max(2, int(len(data) * 0.2))
        tr_data = data[:-n_val]
        val_data = data[-n_val:]
    else:
        tr_data = data
        val_data = []

    t_col0 = time.perf_counter()
    if is_finetune and replay_data:
        mix_tr = list(tr_data) + random.sample(replay_data, min(len(tr_data), len(replay_data)))
    else:
        mix_tr = tr_data
    batch_sz = 32 if len(mix_tr) >= 32 else len(mix_tr)
    batches = [collate_disjoint_batch(mix_tr[i : i + batch_sz], device, max_cf_per_q=64, max_dom_per_q=60) for i in range(0, len(mix_tr), batch_sz)]
    val_batches = [collate_disjoint_batch(val_data, device, max_cf_per_q=64, max_dom_per_q=60)] if val_data else []
    collate_ms = (time.perf_counter() - t_col0) * 1000.0

    t_tr0 = time.perf_counter()
    # Configure optimizer by regime:
    #  - fresh: all parameters
    #  - finetune: trunk + ctx heads (frozen DomHead) + replay
    #  - adapter: frozen cross-schema backbone, ONLY ~325 PerSchemaAdapter params trainable
    if is_adapter:
        for n, p in net.named_parameters():
            p.requires_grad_(n.startswith("adapter.") and n != "adapter.dom_bias")
        train_params = [p for p in net.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(train_params, lr=min(lr, 2.5e-3), weight_decay=2e-2)
    elif is_finetune:
        train_params = [p for n, p in net.named_parameters() if not n.startswith("dom_head")]
        opt = torch.optim.AdamW(train_params, lr=min(lr, 5e-4), weight_decay=5e-3)
    else:
        train_params = list(net.parameters())
        opt = torch.optim.AdamW(train_params, lr=min(lr, 1.5e-3), weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    best_val = float("inf")
    include_dom = not is_finetune and not is_adapter
    if val_batches:
        net.eval()
        with torch.no_grad():
            best_val = sum(
                float(compute_pareto_batch_loss(net, vb, device, include_dom_loss=include_dom).item())
                for vb in val_batches
            ) / len(val_batches)

    net.train()
    for _ in range(epochs):
        random.shuffle(batches)
        for b in batches:
            opt.zero_grad()
            loss = compute_pareto_batch_loss(net, b, device, include_dom_loss=include_dom)
            if is_adapter and net.adapter is not None:
                # Identity-anchored L2 penalty so adapter adapts smoothly only where supported by signal
                loss = (
                    loss
                    + 0.25 * torch.sum((net.adapter.ctx_scale - 1.0) ** 2)
                    + 0.25 * torch.sum(net.adapter.ctx_bias ** 2)
                    + 0.15 * torch.sum(net.adapter.node_res2.weight ** 2)
                    + 0.15 * torch.sum(net.adapter.node_res2.bias ** 2)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(train_params, 1.0)
            opt.step()
        sched.step()
        if val_batches:
            net.eval()
            with torch.no_grad():
                vloss = sum(
                    float(compute_pareto_batch_loss(net, vb, device, include_dom_loss=include_dom).item())
                    for vb in val_batches
                ) / len(val_batches)
            if vloss <= best_val:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            net.train()
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict(best_state)
    train_ms = (time.perf_counter() - t_tr0) * 1000.0

    t_cal0 = time.perf_counter()
    # Keep ZeroShot's calibrated DomHead when transferring (finetune / adapter); calibrate fresh DomHead when training from scratch
    if not is_finetune and not is_adapter:
        calibrate_live_dom_and_platt(net, data, device)
    dom_cal_ms = (time.perf_counter() - t_cal0) * 1000.0

    t_proto0 = time.perf_counter()
    if not is_finetune and not is_adapter:
        protos, thresh = fit_sngp_prototypes(net, data, device, n_clusters=min(24, max(4, len(data) // 2)))
    else:
        protos = np.array(init_weights["prototypes"], dtype=np.float32).reshape(-1, net.H)
        thresh = float(init_weights["uncertaintyThreshold"])
    safe_tune_ms = (time.perf_counter() - t_proto0) * 1000.0

    w_dict = export_counterfactual_weights(
        net,
        protos,
        max(0.35, float(thresh)) if (not is_finetune and not is_adapter) else float(thresh),
    )
    total_ms = (time.perf_counter() - t_start) * 1000.0

    timings = {
        "collateMs": round(collate_ms, 2),
        "trainMs": round(train_ms, 2),
        "domCalMs": round(dom_cal_ms, 2),
        "safeTuneMs": round(safe_tune_ms, 2),
        "totalModelMs": round(total_ms, 2),
    }
    return w_dict, timings


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-adapter", action="store_true")
    args = parser.parse_args()

    ml_root = Path(__file__).resolve().parents[1]
    study_dir = ml_root / "artifacts" / "per_schema_study"
    out_dir = ml_root / "artifacts" / "per_schema_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_dir = ml_root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    zs_weights = json.loads((ml_root / "artifacts" / "counterfactual_weights_platt.json").read_text(encoding="utf-8"))
    replay_real = load_real_counterfactuals(ml_root / "artifacts" / "real_counterfactuals.json")
    gpu_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_dev = torch.device("cpu")
    print(f"=== Training Study Models on {gpu_dev} (only_adapter={args.only_adapter}) ===", flush=True)

    existing_manifest = None
    if args.only_adapter and (out_dir / "manifest.json").exists():
        existing_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest = [m for m in existing_manifest["manifest"] if m["kind"] != "adapter"]
        cold_start_bench = existing_manifest["coldStartBenchN500"]
    else:
        manifest = []
        cold_start_bench = {}

    schema_files = sorted(study_dir.glob("*.json"))
    for sf in schema_files:
        raw = json.loads(sf.read_text(encoding="utf-8"))
        schema_id = raw["schemaId"]
        for split_key, split_name in [("templateSplit", "template_split"), ("filterSplit", "filter_split")]:
            sp_obj = raw[split_key]
            raw_groups = sp_obj["trainGroups"]
            col_500_ms = float(sp_obj["collectionTimingsMs"].get("500", 10000.0))

            if not args.only_adapter:
                # Phase 2: Fresh per-schema training sweep
                for n_tr in FRESH_BUDGETS:
                    data = parse_groups(raw_groups, n_tr)
                    w, tm = train_single_budget(data, None, epochs=30, lr=4e-3, device=gpu_dev, seed=100 + n_tr)
                    mname = f"fresh_{schema_id}_{split_name}_N{n_tr}.json"
                    with open(out_dir / mname, "w", encoding="utf-8") as f:
                        json.dump(w, f)
                    manifest.append({
                        "kind": "fresh",
                        "schemaId": schema_id,
                        "split": split_name,
                        "budget": n_tr,
                        "modelFile": mname,
                        "groupsUsed": len(data),
                        "timings": tm,
                    })
                    print(f"  [Fresh] {schema_id:16s} | {split_name:14s} | N={n_tr:3d} -> {tm['totalModelMs']/1000:.2f}s", flush=True)

                # Phase 2.4 Benchmark at N=500 on GPU & CPU (Book-Author template_split canonical breakdown)
                if schema_id == "book_author" and split_name == "template_split":
                    data500 = parse_groups(raw_groups, 500)
                    _, tm_gpu = train_single_budget(data500, None, epochs=30, lr=4e-3, device=gpu_dev, seed=500)
                    _, tm_cpu = train_single_budget(data500, None, epochs=30, lr=4e-3, device=cpu_dev, seed=500)
                    cold_start_bench = {
                        "schemaId": schema_id,
                        "N": 500,
                        "traceCollectionMs": col_500_ms,
                        "gpuDevice": str(gpu_dev),
                        "gpu": tm_gpu,
                        "cpu": tm_cpu,
                        "totalColdStartGpuS": round((col_500_ms + tm_gpu["totalModelMs"]) / 1000.0, 2),
                        "totalColdStartCpuS": round((col_500_ms + tm_cpu["totalModelMs"]) / 1000.0, 2),
                    }

                # Phase 3: Fine-tuned from zero-shot weights with Stage-2 replay stabilization
                for n_ft in FINETUNE_BUDGETS:
                    data = parse_groups(raw_groups, n_ft)
                    w, tm = train_single_budget(
                        data,
                        copy.deepcopy(zs_weights),
                        epochs=15,
                        lr=5e-4,
                        device=gpu_dev,
                        seed=200 + n_ft,
                        replay_data=replay_real,
                        mode="finetune",
                    )
                    mname = f"ft_{schema_id}_{split_name}_N{n_ft}.json"
                    with open(out_dir / mname, "w", encoding="utf-8") as f:
                        json.dump(w, f)
                    manifest.append({
                        "kind": "finetune",
                        "schemaId": schema_id,
                        "split": split_name,
                        "budget": n_ft,
                        "modelFile": mname,
                        "groupsUsed": len(data),
                        "timings": tm,
                    })
                    print(f"  [FT-ZS] {schema_id:16s} | {split_name:14s} | N={n_ft:3d} -> {tm['totalModelMs']/1000:.2f}s", flush=True)

            # Phase 3B (Adapter): Frozen zero-shot trunk + ~325-param PerSchemaAdapter
            for n_adp in ADAPTER_BUDGETS:
                data = parse_groups(raw_groups, n_adp)
                w, tm = train_single_budget(
                    data,
                    copy.deepcopy(zs_weights),
                    epochs=25,
                    lr=2.5e-3,
                    device=gpu_dev,
                    seed=300 + n_adp,
                    mode="adapter",
                )
                mname = f"adp_{schema_id}_{split_name}_N{n_adp}.json"
                with open(out_dir / mname, "w", encoding="utf-8") as f:
                    json.dump(w, f)
                manifest.append({
                    "kind": "adapter",
                    "schemaId": schema_id,
                    "split": split_name,
                    "budget": n_adp,
                    "modelFile": mname,
                    "groupsUsed": len(data),
                    "timings": tm,
                })
                print(f"  [Adp-ZS] {schema_id:16s} | {split_name:14s} | N={n_adp:3d} -> {tm['totalModelMs']/1000:.2f}s", flush=True)

    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"manifest": manifest, "coldStartBenchN500": cold_start_bench}, f, indent=2)
    with open(res_dir / "phase2_training_cost.json", "w", encoding="utf-8") as f:
        json.dump(cold_start_bench, f, indent=2)
    print(f"Saved {len(manifest)} models + phase2_training_cost.json", flush=True)


if __name__ == "__main__":
    main()
