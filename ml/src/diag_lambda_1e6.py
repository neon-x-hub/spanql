#!/usr/bin/env python3
"""Phase 1.1 Diagnostics A & B: Per-lambda calibration audit and SPECULATE_PARALLEL x same_store MAPE."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from calibrate_dom_head import compute_calibration_report, load_net_from_weights

LAMBDAS = [1e-6, 1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3]
MODE_NAMES = ["PRUNE_JOIN", "CHAIN_TOP_DOWN", "CHAIN_BOTTOM_UP", "SPECULATE_PARALLEL"]


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    weights = json.loads((ml_root / "artifacts" / "counterfactual_weights_platt.json").read_text(encoding="utf-8"))
    raw_cf = json.loads((ml_root / "artifacts" / "real_counterfactuals.json").read_text(encoding="utf-8"))
    net = load_net_from_weights(weights)

    # Diagnostic A: Per-lambda calibration on 496 live Stage-2 plans
    logits_live: List[float] = []
    rows_live: List[Dict[str, float]] = []

    # Diagnostic B: Single-edge counterfactual error sliced by (mode, same_store)
    cf_slices: Dict[str, List[float]] = {}
    plan_mode_slices: Dict[str, List[float]] = {}

    with torch.no_grad():
        for q in raw_cf["queryGroups"]:
            nf = torch.tensor(q["nodeFeats"], dtype=torch.float32)
            ef = torch.tensor(q["edgeFeats"], dtype=torch.float32)
            ep = torch.tensor(q["edgePairs"], dtype=torch.long)
            sp_list = q["sameStorePairs"]
            sp = torch.tensor(sp_list, dtype=torch.long) if sp_list else torch.zeros((0, 2), dtype=torch.long)
            hn, he, _ = net.encode_graph(nf, ef, ep, sp)
            E = len(ef)
            P = len(q["plans"])

            # Map node -> set of same-store peers, and edge -> touches same_store pair
            same_store_edges = set()
            ss_set = {(min(u, v), max(u, v)) for u, v in sp_list}
            # Any edge where parent & child share a store OR either endpoint shares a store with another node in query
            nodes_with_ss = {u for u, v in sp_list} | {v for u, v in sp_list}
            for ei, (pu, cv) in enumerate(q["edgePairs"]):
                if pu in nodes_with_ss or cv in nodes_with_ss:
                    same_store_edges.add(ei)

            pm = torch.tensor([p["modeIdx"] for p in q["plans"]], dtype=torch.long)
            pc = torch.tensor([p["parentCtxIdx"] for p in q["plans"]], dtype=torch.long)
            eg = torch.arange(E, dtype=torch.long).unsqueeze(0).expand(P, E)
            fo = net.forward_context_tuples(hn, he, ep, eg.reshape(-1), pc.reshape(-1), pm.reshape(-1)).view(P, E, 3)
            b_ms = torch.tensor(q["baseScaleMs"], dtype=torch.float32)
            b_by = torch.tensor(q["baseScaleBytes"], dtype=torch.float32)
            rT = torch.clamp(fo[:, :, 0], -0.35, 0.75) * b_ms.unsqueeze(0)
            rB = torch.clamp(fo[:, :, 1], -0.85, 2.0) * b_by.unsqueeze(0)
            p_ms = torch.clamp(torch.tensor([p["schedBaseMs"] for p in q["plans"]], dtype=torch.float32) + rT.sum(dim=1), min=0.2)
            p_b = torch.clamp(torch.tensor([p["schedBaseBytes"] for p in q["plans"]], dtype=torch.float32) + rB.sum(dim=1), min=64.0)

            gT_real = float(q["greedyRealMs"])
            gB_real = float(q["greedyRealBytes"])
            gm = q["greedyModes"]
            g_prune = sum(1 for m in gm if m == 0) / max(1, E)
            g_spec = sum(1 for m in gm if m == 3) / max(1, E)

            feats_q = []
            for pi, p in enumerate(q["plans"]):
                lT = max(0.1, float(p_ms[pi].item()))
                lB = max(64.0, float(p_b[pi].item()))
                lp = sum(1 for m in p["modeIdx"] if m == 0) / max(1, E)
                ls = sum(1 for m in p["modeIdx"] if m == 3) / max(1, E)
                feats_q.append([
                    min(3.0, lT / max(0.1, gT_real)),
                    min(4.0, lB / max(64.0, gB_real)),
                    max(-1.0, min(1.0, (gT_real - lT) / max(0.1, gT_real))),
                    max(-2.0, min(1.0, (gB_real - lB) / max(64.0, gB_real))),
                    0.12,
                    lp, ls, g_prune, g_spec,
                    min(1.0, E / 8.0),
                ])
                r_ms = float(p["realMs"])
                r_b = float(p["realBytes"])
                rows_live.append({
                    "rT": r_ms,
                    "rB": r_b,
                    "gT": gT_real,
                    "gB": gB_real,
                    "lT": lT,
                    "lB": lB,
                })
                has_spec = any(m == 3 for m in p["modeIdx"])
                has_spec_ss = any(m == 3 and ei in same_store_edges for ei, m in enumerate(p["modeIdx"]))
                pct_err_t = abs(lT - r_ms) / max(0.5, r_ms) * 100.0
                if has_spec_ss:
                    plan_mode_slices.setdefault("SPECULATE_PARALLEL x same_store=true", []).append(pct_err_t)
                elif has_spec:
                    plan_mode_slices.setdefault("SPECULATE_PARALLEL x same_store=false", []).append(pct_err_t)
                else:
                    plan_mode_slices.setdefault("NO_SPECULATE (PRUNE/CHAIN only)", []).append(pct_err_t)

            l_q = torch.clamp(net.forward_dominance(torch.tensor(feats_q, dtype=torch.float32)), -15.0, 15.0).numpy()
            logits_live.extend(l_q.tolist())

            # Counterfactual pair accuracy for SPECULATE_PARALLEL
            # fo is over all enumerated plans; evaluate single edge tuples cleanly
            c_e = torch.tensor([c["edgeIdx"] for c in q["cfPairs"]], dtype=torch.long)
            c_p = torch.tensor([c["parentCtx"] for c in q["cfPairs"]], dtype=torch.long)
            c_ma = torch.tensor([c["modeA"] for c in q["cfPairs"]], dtype=torch.long)
            c_mb = torch.tensor([c["modeB"] for c in q["cfPairs"]], dtype=torch.long)
            if len(c_e) > 0:
                o_a = net.forward_context_tuples(hn, he, ep, c_e, c_p, c_ma)
                o_b = net.forward_context_tuples(hn, he, ep, c_e, c_p, c_mb)
                dt_pred = (torch.clamp(o_a[:, 0], -0.35, 0.75) - torch.clamp(o_b[:, 0], -0.35, 0.75)) * b_ms[c_e]
                for ci, c in enumerate(q["cfPairs"]):
                    pred_d = float(dt_pred[ci].item())
                    true_d = float(c["deltaResMs"])
                    rel_err = abs(pred_d - true_d) / max(1.0, abs(true_d), float(b_ms[c["edgeIdx"]].item())) * 100.0
                    involves_spec = (c["modeA"] == 3 or c["modeB"] == 3)
                    ss = c["edgeIdx"] in same_store_edges
                    key = f"{'SPEC' if involves_spec else 'NON_SPEC'} x same_store={str(ss).lower()}"
                    cf_slices.setdefault(key, []).append(rel_err)

    probs = 1.0 / (1.0 + np.exp(-np.array(logits_live)))
    per_lambda_cal = []
    for lam in LAMBDAS:
        y_strict = np.array([1 if (r["rT"] < r["gT"] * 0.99 and r["rB"] < r["gB"] * 0.99) else 0 for r in rows_live], dtype=np.int32)
        y_jimp = np.array([1 if (r["rT"] + lam * r["rB"]) <= (r["gT"] + lam * r["gB"]) * 0.99 else 0 for r in rows_live], dtype=np.int32)
        y_jreg = np.array([1 if (r["rT"] + lam * r["rB"]) > (r["gT"] + lam * r["gB"]) * 1.04 else 0 for r in rows_live], dtype=np.int32)
        rep = compute_calibration_report(probs, y_strict, y_jimp, y_jreg)
        # Also evaluate ECE of predicted scalarized score margin condition vs y_jimp
        pred_jgain = np.array([((r["gT"] + lam * r["gB"]) - (r["lT"] + lam * r["lB"])) / max(0.1, r["gT"] + lam * r["gB"]) for r in rows_live])
        margin_acc_mask = pred_jgain >= 0.14
        per_lambda_cal.append({
            "lambda": lam,
            "posJImprovedPct": rep["posNoLossOrStrictPct"],
            "rocAucVsJImp": rep["rocAucNoLossOrStrict"],
            "eceStrict": rep["eceStrict"],
            "eceVsJImp": rep["eceNoLossOrStrict"],
            "predMargin14AcceptPct": round(float(np.mean(margin_acc_mask) * 100.0), 1),
            "predMargin14RegrJPct": round(float(np.mean(y_jreg[margin_acc_mask]) * 100.0), 1) if np.any(margin_acc_mask) else 0.0,
        })

    print("=== Diagnostic A: Per-Lambda Calibration of Platt DomHead (n=496 Stage-2 Plans) ===")
    for row in per_lambda_cal:
        print(row)

    print("\n=== Diagnostic B1: Plan Latency MAPE Sliced by SPECULATE_PARALLEL x same_store ===")
    for k, vals in sorted(plan_mode_slices.items()):
        arr = np.array(vals)
        print(f"  {k:40s} | n={len(arr):3d} | MAPE={np.mean(arr):6.2f}% | P90={np.percentile(arr, 90):6.2f}%")

    print("\n=== Diagnostic B2: Counterfactual Residual Error Sliced by SPECULATE x same_store ===")
    for k, vals in sorted(cf_slices.items()):
        arr = np.array(vals)
        print(f"  {k:40s} | n={len(arr):4d} | MeanNormErr={np.mean(arr):6.2f}% | P90={np.percentile(arr, 90):6.2f}%")


if __name__ == "__main__":
    main()
