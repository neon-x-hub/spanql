#!/usr/bin/env python3
"""
Disjoint-Union GPU-Vectorized Counterfactual + Pairwise Ranking + Dominance Trainer
for SpanQL's Schema-Agnostic Factored Cost Model.

Stage 1: Schema-balanced pre-training on augmented procedural schemas.
Stage 2: Light calibration on real 64x3 counterfactuals from University & Logistics
         (ml/artifacts/real_counterfactuals.json), live predicted-vs-greedy DomHead
         calibration, and KMeans SNGP prototype threshold calibration.
Also trains an equality-only ablation model for Phase 3 Exp 3C.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans

from model import (
    CF_EDGE_FEAT_DIM,
    CF_NODE_FEAT_DIM,
    CounterfactualCostNet,
    export_counterfactual_weights,
)
from sim_generator import generate_counterfactual_dataset


def soft_clamp(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return 0.05 * x + 0.95 * torch.clamp(x, lo, hi)


def load_real_counterfactuals(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    out: List[Dict[str, Any]] = []
    for q in raw["queryGroups"]:
        nf = np.array(q["nodeFeats"], dtype=np.float32)
        ef = np.array(q["edgeFeats"], dtype=np.float32)
        if len(nf) == 0 or len(ef) == 0 or len(q["plans"]) < 2:
            continue
        E_q = len(ef)
        b_ms = [float(x) for x in q["baseScaleMs"]]
        plans = []
        for p in q["plans"]:
            m_idx = p["modeIdx"]
            # Weight edges cleanly: critical chained/pruned edges get 1.0; parallel sibling gets normalized bottleneck weight
            cw_arr = []
            spec_scales = [b_ms[ei] for ei, m in enumerate(m_idx) if m == 3]
            max_spec = max(spec_scales) if spec_scales else 1.0
            for ei, m in enumerate(m_idx):
                if m == 3:
                    cw_arr.append(1.0 if b_ms[ei] >= max_spec * 0.85 else 0.15)
                else:
                    cw_arr.append(1.0)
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
        ]
        dom_pairs = [(d["domFeatures10"], float(d["strictDom"])) for d in q["domPairs"]]
        out.append({
            "schema_id": f"{q['schemaId']}_{q['poolCap']}",
            "node_feats": nf,
            "edge_feats": ef,
            "edge_pairs": q["edgePairs"],
            "same_store_pairs": q["sameStorePairs"],
            "base_scale_ms": [float(x) for x in q["baseScaleMs"]],
            "base_scale_bytes": [float(x) for x in q["baseScaleBytes"]],
            "node_card_targets": np.array(q["nodeCardTargets"], dtype=np.float32),
            "node_width_targets": np.array(q["nodeWidthTargets"], dtype=np.float32),
            "greedy_modes": q["greedyModes"],
            "greedy_real_ms": float(q["greedyRealMs"]),
            "greedy_real_bytes": float(q["greedyRealBytes"]),
            "plans": plans,
            "cf_pairs": cf_pairs,
            "dom_pairs": dom_pairs,
        })
    return out


def collate_disjoint_batch(batch: List[Dict[str, Any]], device: torch.device, max_cf_per_q: int = 32, max_dom_per_q: int = 40) -> Dict[str, Any]:
    nf_l, ef_l, ct_l, wt_l = [], [], [], []
    ep_l, sp_l = [], []

    cf_e, cf_p, cf_ma, cf_mb, cf_dt, cf_db = [], [], [], [], [], []
    # Plan tuples flattened + per-plan segment indices
    pt_e, pt_pctx, pt_m, pt_plan_id, pt_base_ms, pt_base_b = [], [], [], [], [], []
    sched_ms_l, sched_b_l, real_ms_l, real_b_l = [], [], [], []
    # Pairwise ranking pairs within the same query (global plan index a < b)
    rank_i, rank_j, rank_j_margin, rank_strict = [], [], [], []

    dom_f_l, dom_y_l = [], []

    n_off = 0
    e_off = 0
    p_off = 0
    lam = 0.00005

    for tr in batch:
        nf = tr["node_feats"]
        ef = tr["edge_feats"]
        V = len(nf)
        E = len(ef)
        nf_l.append(nf)
        ef_l.append(ef)
        ct_l.append(tr["node_card_targets"])
        wt_l.append(tr["node_width_targets"])

        for u, v in tr["edge_pairs"]:
            ep_l.append((u + n_off, v + n_off))
        for u, v in tr["same_store_pairs"]:
            sp_l.append((u + n_off, v + n_off))

        cf_list = tr["cf_pairs"]
        if len(cf_list) > max_cf_per_q:
            cf_list = random.sample(cf_list, max_cf_per_q)
        for c in cf_list:
            cf_e.append(int(c[0]) + e_off)
            cf_p.append(int(c[1]))
            cf_ma.append(int(c[2]))
            cf_mb.append(int(c[3]))
            cf_dt.append(max(-2.5, min(2.5, float(c[4]))))
            cf_db.append(max(-3.0, min(3.0, float(c[5]))))

        plans = tr["plans"]
        P = len(plans)
        b_ms = tr["base_scale_ms"]
        b_by = tr["base_scale_bytes"]
        if P >= 2 and E >= 1:
            for pi, pl in enumerate(plans):
                g_pid = p_off + pi
                sched_ms_l.append(pl["sched_ms"])
                sched_b_l.append(pl["sched_bytes"])
                real_ms_l.append(pl["real_ms"])
                real_b_l.append(pl["real_bytes"])
                cw_vec = pl.get("crit_w", [1.0] * E)
                for e_local in range(E):
                    pt_e.append(e_off + e_local)
                    pt_pctx.append(pl["parent_ctx"][e_local])
                    pt_m.append(pl["mode_idx"][e_local])
                    pt_plan_id.append(g_pid)
                    pt_base_ms.append(b_ms[e_local] * float(cw_vec[e_local]))
                    pt_base_b.append(b_by[e_local])

            mean_t = max(5.0, float(np.mean([x["real_ms"] for x in plans])))
            mean_b = max(1024.0, float(np.mean([x["real_bytes"] for x in plans])))
            j_vals = [x["real_ms"] + lam * x["real_bytes"] for x in plans]
            j_scale = max(5.0, float(np.mean(j_vals)))

            # Sample up to 64 pairs per query for fast O(P) ranking
            n_pairs = min(64, P * (P - 1))
            for _ in range(n_pairs):
                ia = random.randrange(P)
                ib = random.randrange(P)
                if ia == ib:
                    continue
                if j_vals[ia] < j_vals[ib] - 0.03 * j_scale:
                    rank_i.append(p_off + ia)
                    rank_j.append(p_off + ib)
                    rank_j_margin.append(j_scale)
                    sd = 1.0 if (
                        plans[ia]["real_ms"] < plans[ib]["real_ms"] - 0.05 * mean_t
                        and plans[ia]["real_bytes"] < plans[ib]["real_bytes"] - 0.05 * mean_b
                    ) else 0.0
                    rank_strict.append(sd)
            p_off += P

        dom_list = tr["dom_pairs"]
        if len(dom_list) > max_dom_per_q:
            dom_list = random.sample(dom_list, max_dom_per_q)
        for df10, dy in dom_list:
            dom_f_l.append(df10)
            dom_y_l.append(dy)

        n_off += V
        e_off += E

    out: Dict[str, Any] = {
        "nf": torch.tensor(np.concatenate(nf_l, axis=0), dtype=torch.float32, device=device),
        "ef": torch.tensor(np.concatenate(ef_l, axis=0), dtype=torch.float32, device=device),
        "ep": torch.tensor(ep_l, dtype=torch.long, device=device),
        "sp": torch.tensor(sp_l, dtype=torch.long, device=device) if sp_l else torch.zeros((0, 2), dtype=torch.long, device=device),
        "c_targ": torch.tensor(np.concatenate(ct_l, axis=0), dtype=torch.float32, device=device),
        "w_targ": torch.tensor(np.concatenate(wt_l, axis=0), dtype=torch.float32, device=device),
    }
    if cf_e:
        out["cf_e"] = torch.tensor(cf_e, dtype=torch.long, device=device)
        out["cf_p"] = torch.tensor(cf_p, dtype=torch.long, device=device)
        out["cf_ma"] = torch.tensor(cf_ma, dtype=torch.long, device=device)
        out["cf_mb"] = torch.tensor(cf_mb, dtype=torch.long, device=device)
        out["cf_dt"] = torch.tensor(cf_dt, dtype=torch.float32, device=device)
        out["cf_db"] = torch.tensor(cf_db, dtype=torch.float32, device=device)
    if pt_e:
        out["P"] = p_off
        out["pt_e"] = torch.tensor(pt_e, dtype=torch.long, device=device)
        out["pt_pctx"] = torch.tensor(pt_pctx, dtype=torch.long, device=device)
        out["pt_m"] = torch.tensor(pt_m, dtype=torch.long, device=device)
        out["pt_pid"] = torch.tensor(pt_plan_id, dtype=torch.long, device=device)
        out["pt_bms"] = torch.tensor(pt_base_ms, dtype=torch.float32, device=device)
        out["pt_bb"] = torch.tensor(pt_base_b, dtype=torch.float32, device=device)
        out["sched_ms"] = torch.tensor(sched_ms_l, dtype=torch.float32, device=device)
        out["sched_b"] = torch.tensor(sched_b_l, dtype=torch.float32, device=device)
        out["real_ms"] = torch.tensor(real_ms_l, dtype=torch.float32, device=device)
        out["real_b"] = torch.tensor(real_b_l, dtype=torch.float32, device=device)
    if rank_i:
        out["ri"] = torch.tensor(rank_i, dtype=torch.long, device=device)
        out["rj"] = torch.tensor(rank_j, dtype=torch.long, device=device)
        out["rj_sc"] = torch.tensor(rank_j_margin, dtype=torch.float32, device=device)
        out["r_sd"] = torch.tensor(rank_strict, dtype=torch.float32, device=device)
    if dom_f_l:
        out["dom_f"] = torch.tensor(dom_f_l, dtype=torch.float32, device=device)
        out["dom_y"] = torch.tensor(dom_y_l, dtype=torch.float32, device=device)
    return out


def compute_batch_loss(net: CounterfactualCostNet, b: Dict[str, Any], device: torch.device) -> torch.Tensor:
    hn, he, cw = net.encode_graph(b["nf"], b["ef"], b["ep"], b["sp"])

    # 1. Node card & width loss
    c_pred, c_lv = cw[:, 0], torch.clamp(cw[:, 1], -4.0, 3.0)
    w_pred, w_lv = cw[:, 2], torch.clamp(cw[:, 3], -4.0, 3.0)
    loss_cw = (
        F.smooth_l1_loss(c_pred, b["c_targ"])
        + F.smooth_l1_loss(w_pred, b["w_targ"])
        + 0.15 * torch.mean(0.5 * torch.exp(-c_lv) * (c_pred - b["c_targ"]) ** 2 + 0.5 * c_lv)
        + 0.15 * torch.mean(0.5 * torch.exp(-w_lv) * (w_pred - b["w_targ"]) ** 2 + 0.5 * w_lv)
    )

    # 2. Single-edge counterfactual residual loss
    loss_cf = torch.tensor(0.0, device=device)
    if "cf_e" in b:
        oa = net.forward_context_tuples(hn, he, b["ep"], b["cf_e"], b["cf_p"], b["cf_ma"])
        ob = net.forward_context_tuples(hn, he, b["ep"], b["cf_e"], b["cf_p"], b["cf_mb"])
        drt = soft_clamp(ob[:, 0], -0.35, 0.75) - soft_clamp(oa[:, 0], -0.35, 0.75)
        drb = soft_clamp(ob[:, 1], -0.85, 2.0) - soft_clamp(oa[:, 1], -0.85, 2.0)
        loss_cf = F.smooth_l1_loss(drt, b["cf_dt"]) + F.smooth_l1_loss(drb, b["cf_db"])

    # 3. Plan-level prediction & Pairwise ranking loss
    loss_plan = torch.tensor(0.0, device=device)
    loss_rank = torch.tensor(0.0, device=device)
    loss_reg = torch.tensor(0.0, device=device)
    if "pt_e" in b:
        P = b["P"]
        po = net.forward_context_tuples(hn, he, b["ep"], b["pt_e"], b["pt_pctx"], b["pt_m"])
        rt_raw = soft_clamp(po[:, 0], -0.35, 0.75)
        rb_raw = soft_clamp(po[:, 1], -0.85, 2.0)
        loss_reg = 0.25 * torch.mean(rt_raw ** 2) + 0.05 * torch.mean(rb_raw ** 2)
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
            loss_rank = sum(rank_terms) / len(rank_terms) if rank_terms else torch.tensor(0.0, device=device)
            if b["r_sd"].sum() > 0:
                sd_hinge = (
                    F.relu((pred_t[ri] - pred_t[rj]) / torch.clamp(b["real_ms"][rj], min=5.0) + 0.03)
                    + F.relu((pred_b[ri] - pred_b[rj]) / torch.clamp(b["real_b"][rj], min=1024.0) + 0.03)
                ) * b["r_sd"]
                loss_rank = loss_rank + 0.8 * (sd_hinge.sum() / (b["r_sd"].sum() + 1e-6))

    # 4. Dominance Classifier BCE with OOD negative augmentation
    loss_dom = torch.tensor(0.0, device=device)
    if "dom_f" in b:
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

    return 0.6 * loss_cw + 1.0 * loss_cf + 1.1 * loss_plan + 1.4 * loss_rank + 0.6 * loss_dom + loss_reg


def evaluate_batches(net: CounterfactualCostNet, batches: List[Dict[str, Any]], device: torch.device) -> float:
    net.eval()
    vals = []
    with torch.no_grad():
        for b in batches:
            vals.append(float(compute_batch_loss(net, b, device).item()))
    net.train()
    return float(np.mean(vals)) if vals else 0.0


def fit_sngp_prototypes(net: CounterfactualCostNet, train_data: List[Dict[str, Any]], device: torch.device, n_clusters: int = 32) -> Tuple[np.ndarray, float]:
    net.eval()
    embeds = []
    with torch.no_grad():
        for i in range(0, min(1200, len(train_data)), 64):
            sub = train_data[i : i + 64]
            b = collate_disjoint_batch(sub, device, max_cf_per_q=1, max_dom_per_q=1)
            hn, _, _ = net.encode_graph(b["nf"], b["ef"], b["ep"], b["sp"])
            embeds.append(hn.cpu().numpy())
    all_emb = np.concatenate(embeds, axis=0)
    k = min(n_clusters, len(all_emb))
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(all_emb)
    protos = km.cluster_centers_.astype(np.float32)

    H = net.H
    dists = [math.sqrt(float(np.min(np.sum((protos - v[None, :]) ** 2, axis=1))) / H) for v in all_emb]
    thresh_p96 = float(np.percentile(dists, 96))
    return protos, thresh_p96


def train_pipeline(
    train_sim: List[Dict[str, Any]],
    val_sim: List[Dict[str, Any]],
    real_data: List[Dict[str, Any]],
    hidden_dim: int,
    epochs_s1: int,
    epochs_s2: int,
    lr: float,
    device: torch.device,
) -> Tuple[CounterfactualCostNet, np.ndarray, float, Dict[str, Any]]:
    net = CounterfactualCostNet(CF_NODE_FEAT_DIM, CF_EDGE_FEAT_DIM, hidden_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs_s1))

    # Pre-build balanced Stage-1 batches on GPU
    by_schema: Dict[Any, List[Dict[str, Any]]] = {}
    for tr in train_sim:
        by_schema.setdefault(tr["schema_id"], []).append(tr)
    schema_keys = list(by_schema.keys())
    balanced_list = []
    max_len = max(len(by_schema[k]) for k in schema_keys)
    for qi in range(max_len):
        for sk in schema_keys:
            arr = by_schema[sk]
            balanced_list.append(arr[qi % len(arr)])
    random.shuffle(balanced_list)

    train_batches = [collate_disjoint_batch(balanced_list[i : i + 64], device) for i in range(0, len(balanced_list), 64)]
    val_batches = [collate_disjoint_batch(val_sim[i : i + 64], device) for i in range(0, len(val_sim), 64)]

    best_val = float("inf")
    best_state = None
    t0 = time.time()

    for ep in range(1, epochs_s1 + 1):
        net.train()
        random.shuffle(train_batches)
        ep_losses = []
        for b in train_batches:
            opt.zero_grad()
            loss = compute_batch_loss(net, b, device)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
            ep_losses.append(float(loss.item()))
        sched.step()
        val_loss = evaluate_batches(net, val_batches, device)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep % 3 == 0 or ep == epochs_s1:
            print(f"  [Stage 1 Ep {ep:02d}/{epochs_s1}] train={np.mean(ep_losses):.4f} val={val_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)

    if best_state is not None:
        net.load_state_dict(best_state)
    s1_time = time.time() - t0

    stage2_stats = {}
    if real_data and epochs_s2 > 0:
        real_batch = [collate_disjoint_batch(real_data, device, max_cf_per_q=64, max_dom_per_q=100)]
        pre_real_val = evaluate_batches(net, real_batch, device)
        opt2 = torch.optim.AdamW(net.parameters(), lr=lr * 0.35, weight_decay=2e-4)
        replay_qs = random.sample(train_sim, min(96, len(train_sim)))
        best_r = pre_real_val
        best_s2 = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        for ep in range(1, epochs_s2 + 1):
            net.train()
            mix_qs = list(real_data) * 2 + random.sample(replay_qs, min(len(real_data) * 2, len(replay_qs)))
            random.shuffle(mix_qs)
            for i in range(0, len(mix_qs), 32):
                b = collate_disjoint_batch(mix_qs[i : i + 32], device, max_cf_per_q=64, max_dom_per_q=80)
                opt2.zero_grad()
                l2 = compute_batch_loss(net, b, device)
                l2.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                opt2.step()
            r_val = evaluate_batches(net, real_batch, device)
            if r_val <= best_r:
                best_r = r_val
                best_s2 = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        net.load_state_dict(best_s2)

        # Live predicted-vs-greedy DomHead calibration on real University & Logistics queries
        net.eval()
        live_f, live_y = [], []
        with torch.no_grad():
            for tr in real_data:
                nf_t = torch.tensor(tr["node_feats"], dtype=torch.float32, device=device)
                ef_t = torch.tensor(tr["edge_feats"], dtype=torch.float32, device=device)
                ep_t = torch.tensor(tr["edge_pairs"], dtype=torch.long, device=device)
                sp_t = torch.tensor(tr["same_store_pairs"], dtype=torch.long, device=device) if tr["same_store_pairs"] else torch.zeros((0, 2), dtype=torch.long, device=device)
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
                    dy = 1.0 if (strict_w or one10_w) else 0.0
                    live_f.append([
                        min(3.0, lT / gT), min(4.0, lB / gB),
                        max(-1.0, min(1.0, (gT - lT) / gT)), max(-2.0, min(1.0, (gB - lB) / gB)),
                        0.12, lp, ls, gp, gs, min(1.0, E / 8.0),
                    ])
                    live_y.append(dy)

        if live_f:
            net.train()
            dom_opt = torch.optim.AdamW(list(net.dom_head1.parameters()) + list(net.dom_head2.parameters()), lr=3e-3)
            dft = torch.tensor(live_f, dtype=torch.float32, device=device)
            dyt = torch.tensor(live_y, dtype=torch.float32, device=device)
            for _ in range(55):
                dom_opt.zero_grad()
                ood = dft[: max(4, len(dft) // 4)].clone()
                ood[:, 4] = torch.rand_like(ood[:, 4]) * 1.4 + 0.75
                comb_y = torch.cat([dyt, torch.zeros(len(ood), device=device)], dim=0)
                n_p = max(1.0, float(comb_y.sum().item()))
                n_n = max(1.0, float(len(comb_y) - n_p))
                pw_live = torch.tensor([min(4.0, max(1.0, n_n / n_p))], device=device)
                dl = F.binary_cross_entropy_with_logits(
                    net.forward_dominance(torch.cat([dft, ood], dim=0)),
                    comb_y,
                    pos_weight=pw_live,
                )
                dl.backward()
                dom_opt.step()

        post_real_val = evaluate_batches(net, real_batch, device)
        stage2_stats = {
            "real_groups": len(real_data),
            "pre_real_val": round(pre_real_val, 4),
            "post_real_val": round(post_real_val, 4),
            "live_dom_pairs": len(live_f),
        }
        print(f"  [Stage 2 Calibration] groups={len(real_data)} real_val: {pre_real_val:.4f} -> {post_real_val:.4f} (live_dom={len(live_f)})", flush=True)

    protos, thresh = fit_sngp_prototypes(net, train_sim + real_data, device, n_clusters=32)
    stats = {
        "param_count": int(sum(p.numel() for p in net.parameters())),
        "s1_best_val": round(best_val, 4),
        "s1_time_s": round(s1_time, 2),
        "sngp_thresh_p92": round(thresh, 4),
        "stage2": stage2_stats,
    }
    return net, protos, thresh, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--schemas", type=int, default=220)
    parser.add_argument("--queries-per-schema", type=int, default=20)
    parser.add_argument("--hidden-dim", type=int, default=24)
    parser.add_argument("--epochs-s1", type=int, default=20)
    parser.add_argument("--epochs-s2", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    random.seed(2027)
    np.random.seed(2027)
    torch.manual_seed(2027)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training CounterfactualCostNet (H={args.hidden_dim}) on device: {device}", flush=True)

    ml_root = Path(__file__).resolve().parents[1]
    art_dir = ml_root / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    real_path = art_dir / "real_counterfactuals.json"
    real_data = load_real_counterfactuals(real_path) if real_path.exists() else []

    t_gen = time.time()
    full_sim = generate_counterfactual_dataset(args.schemas, args.queries_per_schema, seed=2027, equality_only=False)
    print(
        f"Generated {len(full_sim)} schema-balanced Stage-1 queries in {time.time()-t_gen:.1f}s "
        f"({sum(len(q['cf_pairs']) for q in full_sim)} cf pairs, {sum(len(q['dom_pairs']) for q in full_sim)} dom pairs)",
        flush=True,
    )

    val_schemas = set(range(args.schemas - 20, args.schemas))
    train_sim = [q for q in full_sim if q["schema_id"] not in val_schemas]
    val_sim = [q for q in full_sim if q["schema_id"] in val_schemas]

    print("=== Training Full Operator-Mixed Counterfactual Model ===", flush=True)
    net_full, prot_full, th_full, st_full = train_pipeline(
        train_sim, val_sim, real_data, args.hidden_dim, args.epochs_s1, args.epochs_s2, args.lr, device
    )
    with open(art_dir / "counterfactual_weights.json", "w", encoding="utf-8") as f:
        json.dump(export_counterfactual_weights(net_full, prot_full, th_full), f)

    # Also save Sim-Only ablation (no Stage 2) for Exp 3A
    print("=== Saving Sim-Only Counterfactual Ablation ===", flush=True)
    net_sim, prot_sim, th_sim, st_sim = train_pipeline(
        train_sim, val_sim, [], args.hidden_dim, args.epochs_s1, 0, args.lr, device
    )
    with open(art_dir / "counterfactual_weights_sim_only.json", "w", encoding="utf-8") as f:
        json.dump(export_counterfactual_weights(net_sim, prot_sim, th_sim), f)

    print("=== Training Equality-Only Ablation Model (Exp 3C) ===", flush=True)
    eq_sim = generate_counterfactual_dataset(args.schemas, max(12, args.queries_per_schema // 2), seed=3031, equality_only=True)
    train_eq = [q for q in eq_sim if q["schema_id"] not in val_schemas]
    val_eq = [q for q in eq_sim if q["schema_id"] in val_schemas]
    net_eq, prot_eq, th_eq, st_eq = train_pipeline(
        train_eq, val_eq, [], args.hidden_dim, max(14, args.epochs_s1 - 4), 0, args.lr, device
    )
    with open(art_dir / "counterfactual_weights_eq_only.json", "w", encoding="utf-8") as f:
        json.dump(export_counterfactual_weights(net_eq, prot_eq, th_eq), f)

    summary = {"full_model": st_full, "sim_only_ablation": st_sim, "eq_only_ablation": st_eq}
    with open(art_dir / "counterfactual_training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("Training complete. Summary:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
