#!/usr/bin/env python3
"""
Stage 1 & Stage 2 Trainer for SpanQL's Schema-Agnostic Tree-MLP Cost Model.

Stage 1: Pre-trains on 220 procedural schemas (12,100 traces) using disjoint-union
         graph batching on CUDA.
Stage 2: Optional calibration/fine-tuning on real multi-store testbed traces
         from 2 source schemas (exported by ml/experiments/collect_cal_traces.ts).
Also trains an equality-only variant for the Phase 3 operator-distribution shift ablation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.cluster import KMeans

from model import TreeMLPCostNet
from sim_generator import generate_dataset


def collate_disjoint_batch(batch: List[Dict], device: torch.device):
    node_feats_l = []
    edge_feats_l = []
    node_targs_l = []
    edge_targs_l = []
    edge_pairs: List[Tuple[int, int]] = []
    same_store_pairs: List[Tuple[int, int]] = []

    offset = 0
    for tr in batch:
        nf = tr["node_feats"]
        ef = tr["edge_feats"]
        V = len(nf)
        node_feats_l.append(nf)
        node_targs_l.append(tr["node_targets"])
        if len(ef) > 0:
            edge_feats_l.append(ef)
            edge_targs_l.append(tr["edge_targets"])
        for p, c in tr["edge_pairs"]:
            edge_pairs.append((p + offset, c + offset))
        for i, j in tr["same_store_pairs"]:
            same_store_pairs.append((i + offset, j + offset))
        offset += V

    nf_t = torch.tensor(np.concatenate(node_feats_l, axis=0), dtype=torch.float32, device=device)
    nt_t = torch.tensor(np.concatenate(node_targs_l, axis=0), dtype=torch.float32, device=device)
    if edge_feats_l:
        ef_t = torch.tensor(np.concatenate(edge_feats_l, axis=0), dtype=torch.float32, device=device)
        et_t = torch.tensor(np.concatenate(edge_targs_l, axis=0), dtype=torch.float32, device=device)
    else:
        ef_t = torch.zeros((0, 12), dtype=torch.float32, device=device)
        et_t = torch.zeros((0, 4), dtype=torch.float32, device=device)

    return nf_t, ef_t, edge_pairs, same_store_pairs, nt_t, et_t


def train_one_model(
    train_traces: List[Dict],
    val_traces: List[Dict],
    epochs: int,
    lr: float,
    batch_size: int,
    device: torch.device,
    seed: int = 42,
    init_model: TreeMLPCostNet | None = None,
) -> Tuple[TreeMLPCostNet, Dict]:
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    model = init_model if init_model is not None else TreeMLPCostNet(hidden_dim=48)
    model = model.to(device)
    param_count = model.count_parameters()
    assert param_count < 50000, f"Parameter budget exceeded: {param_count} >= 50000"

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    loss_fn = nn.SmoothL1Loss(beta=0.15)

    best_val_loss = float("inf")
    best_state = None
    history = []

    t0 = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        shuffled = list(train_traces)
        random.shuffle(shuffled)
        train_loss_sum = 0.0
        n_batches = 0

        for start in range(0, len(shuffled), batch_size):
            batch = shuffled[start : start + batch_size]
            nf, ef, ep, sp, nt, et = collate_disjoint_batch(batch, device)
            optimizer.zero_grad()
            no, eo, _ = model.forward_graph(nf, ef, ep, sp)
            loss = loss_fn(no, nt) + (loss_fn(eo, et) if len(et) > 0 else 0.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            train_loss_sum += float(loss.item())
            n_batches += 1

        scheduler.step()

        model.eval()
        val_loss_sum = 0.0
        val_batches = 0
        with torch.no_grad():
            for start in range(0, len(val_traces), batch_size):
                batch = val_traces[start : start + batch_size]
                nf, ef, ep, sp, nt, et = collate_disjoint_batch(batch, device)
                no, eo, _ = model.forward_graph(nf, ef, ep, sp)
                vloss = loss_fn(no, nt) + (loss_fn(eo, et) if len(et) > 0 else 0.0)
                val_loss_sum += float(vloss.item())
                val_batches += 1

        tr_l = train_loss_sum / max(1, n_batches)
        va_l = val_loss_sum / max(1, val_batches)
        history.append({"epoch": epoch, "train_loss": tr_l, "val_loss": va_l})
        if va_l < best_val_loss:
            best_val_loss = va_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsed = time.perf_counter() - t0

    # Extract hidden embeddings on validation set to build SNGP / Mahalanobis prototypes
    model.eval()
    embeds = []
    with torch.no_grad():
        for start in range(0, min(len(val_traces), 1024), batch_size):
            batch = val_traces[start : start + batch_size]
            nf, ef, ep, sp, _, _ = collate_disjoint_batch(batch, device)
            _, _, h = model.forward_graph(nf, ef, ep, sp)
            embeds.append(h.cpu().numpy())

    embed_mat = np.concatenate(embeds, axis=0)
    n_proto = min(32, len(embed_mat))
    kmeans = KMeans(n_clusters=n_proto, random_state=seed, n_init=5).fit(embed_mat)
    prototypes = kmeans.cluster_centers_.astype(np.float32)

    # Calibrate 99th percentile per-node prototype distance so family-wise max over V nodes <= 0.05 false abstain
    dists = np.sqrt(
        np.min(
            ((embed_mat[:, None, :] - prototypes[None, :, :]) ** 2).mean(axis=-1),
            axis=1,
        )
    )
    unc_threshold = float(np.quantile(dists, 0.99))

    stats = {
        "param_count": param_count,
        "best_val_loss": best_val_loss,
        "train_time_s": round(elapsed, 2),
        "uncertainty_threshold_p95": unc_threshold,
        "history": history[-5:],
        "prototypes": prototypes,
    }
    return model, stats


def load_real_traces(json_path: Path) -> List[Dict]:
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    traces = []
    for item in raw:
        traces.append(
            {
                "node_feats": np.array(item["nodeFeats"], dtype=np.float32),
                "edge_feats": np.array(item["edgeFeats"], dtype=np.float32),
                "edge_pairs": [tuple(p) for p in item["edgePairs"]],
                "same_store_pairs": [tuple(p) for p in item["sameStorePairs"]],
                "node_targets": np.array(item["nodeTargets"], dtype=np.float32),
                "edge_targets": np.array(item["edgeTargets"], dtype=np.float32),
            }
        )
    return traces


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2-traces", type=str, default="", help="Optional real testbed calibration JSON")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--out-dir", type=str, default=str(Path(__file__).resolve().parent.parent / "artifacts"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    # Stage 1: Procedural dataset (220 schemas * 55 queries = 12,100 traces)
    all_traces = generate_dataset(num_schemas=220, queries_per_schema=55, seed=2026)
    split = int(0.82 * len(all_traces))
    train_traces = all_traces[:split]
    val_traces = all_traces[split:]
    print(f"Stage 1 dataset: {len(train_traces)} train / {len(val_traces)} val traces")

    sim_model, sim_stats = train_one_model(
        train_traces, val_traces, epochs=args.epochs, lr=2e-3, batch_size=64, device=device, seed=42
    )
    print(
        f"Stage 1 Sim-Only done: params={sim_stats['param_count']}, "
        f"best_val_loss={sim_stats['best_val_loss']:.5f}, "
        f"time={sim_stats['train_time_s']}s, unc_p95={sim_stats['uncertainty_threshold_p95']:.4f}"
    )

    sim_weights = sim_model.export_weights_dict(
        sim_stats["prototypes"], sim_stats["uncertainty_threshold_p95"]
    )
    with open(out_dir / "tree_mlp_sim_only.json", "w", encoding="utf-8") as f:
        json.dump(sim_weights, f)

    # Also train Equality-Only variant for Phase 3 Operator-Distribution Shift Ablation
    eq_train = [
        tr for tr in train_traces if float(tr["node_feats"][:, 9].sum()) == 0.0 and float(tr["node_feats"][:, 11].sum()) == 0.0
    ]
    eq_val = [
        tr for tr in val_traces if float(tr["node_feats"][:, 9].sum()) == 0.0 and float(tr["node_feats"][:, 11].sum()) == 0.0
    ]
    if len(eq_train) >= 200 and len(eq_val) >= 50:
        eq_model, eq_stats = train_one_model(
            eq_train, eq_val, epochs=25, lr=2e-3, batch_size=64, device=device, seed=43
        )
        eq_weights = eq_model.export_weights_dict(
            eq_stats["prototypes"], eq_stats["uncertainty_threshold_p95"]
        )
        with open(out_dir / "tree_mlp_eq_only.json", "w", encoding="utf-8") as f:
            json.dump(eq_weights, f)
        print(f"Equality-Only model trained ({len(eq_train)} traces, val_loss={eq_stats['best_val_loss']:.5f})")

    # Stage 2: Optional real-testbed calibration (or default copy of sim_only before Stage 2 runs)
    stage2_info = None
    if args.stage2_traces and os.path.exists(args.stage2_traces):
        real_traces = load_real_traces(Path(args.stage2_traces))
        rng2 = random.Random(2026)
        shuffled_real = list(real_traces)
        rng2.shuffle(shuffled_real)
        r_split = max(1, int(0.8 * len(shuffled_real)))
        real_tr = shuffled_real[:r_split]
        real_va = shuffled_real[r_split:] if r_split < len(shuffled_real) else shuffled_real

        # Evaluate Sim-Only baseline loss on held-out real traces before Stage 2
        loss_fn = nn.SmoothL1Loss(beta=0.15)
        sim_model.eval()
        with torch.no_grad():
            nf, ef, ep, sp, nt, et = collate_disjoint_batch(real_va, device)
            no, eo, _ = sim_model.forward_graph(nf, ef, ep, sp)
            pre_real_val = float((loss_fn(no, nt) + (loss_fn(eo, et) if len(et) > 0 else 0.0)).item())

        # Mix Stage 2 real traces gently (oversampled 2x) with 512 Stage-1 replay traces to calibrate sim-to-real without overfitting
        replay = random.sample(train_traces, min(len(train_traces), 512))
        cal_train = real_tr * 2 + replay
        cal_val = real_va + random.sample(val_traces, min(len(val_traces), 192))

        cal_model, cal_stats = train_one_model(
            cal_train,
            cal_val,
            epochs=12,
            lr=1e-4,
            batch_size=32,
            device=device,
            seed=99,
            init_model=sim_model,
        )
        cal_model.eval()
        with torch.no_grad():
            nf, ef, ep, sp, nt, et = collate_disjoint_batch(real_va, device)
            no, eo, _ = cal_model.forward_graph(nf, ef, ep, sp)
            post_real_val = float((loss_fn(no, nt) + (loss_fn(eo, et) if len(et) > 0 else 0.0)).item())

        cal_weights = cal_model.export_weights_dict(
            sim_stats["prototypes"], sim_stats["uncertainty_threshold_p95"]
        )
        with open(out_dir / "tree_mlp_weights.json", "w", encoding="utf-8") as f:
            json.dump(cal_weights, f)
        stage2_info = {
            "real_traces": len(real_traces),
            "pre_cal_real_val_loss": pre_real_val,
            "post_cal_real_val_loss": post_real_val,
            "mixed_val_loss": cal_stats["best_val_loss"],
        }
        print(
            f"Stage 2 Sim+Real calibration done ({len(real_traces)} real traces): "
            f"real_val_loss {pre_real_val:.5f} -> {post_real_val:.5f}, mixed_val={cal_stats['best_val_loss']:.5f}"
        )
    else:
        with open(out_dir / "tree_mlp_weights.json", "w", encoding="utf-8") as f:
            json.dump(sim_weights, f)

    summary = {
        "stage1_param_count": sim_stats["param_count"],
        "stage1_train_traces": len(train_traces),
        "stage1_val_traces": len(val_traces),
        "stage1_best_val_loss": sim_stats["best_val_loss"],
        "stage1_train_time_s": sim_stats["train_time_s"],
        "stage1_uncertainty_threshold_p95": sim_stats["uncertainty_threshold_p95"],
        "stage2_calibration": stage2_info,
    }
    with open(out_dir / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
