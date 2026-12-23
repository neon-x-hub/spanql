#!/usr/bin/env python3
"""
Step 1: Dominance Head Calibration Audit (ROC-AUC, Reliability Diagram / ECE, Threshold Sweep)
on all 15,480 Stage-2 real dominance pairs and deployment-matched predicted-vs-greedy pairs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from model import CF_EDGE_FEAT_DIM, CF_NODE_FEAT_DIM, CounterfactualCostNet


def load_net_from_weights(w: Dict[str, Any], use_adapter: bool = False) -> CounterfactualCostNet:
    has_adp = "adapter" in w and w["adapter"] is not None
    bdim = w["adapter"]["bottleneckDim"] if has_adp else 6
    net = CounterfactualCostNet(
        w["nodeFeatDim"],
        w["edgeFeatDim"],
        w["hiddenDim"],
        use_adapter=(use_adapter or has_adp),
        adapter_bottleneck=bdim,
    )
    H = w["hiddenDim"]
    sd: Dict[str, Any] = {
        "node_in1.weight": torch.tensor(w["nodeIn1W"]).view(H, w["nodeFeatDim"]),
        "node_in1.bias": torch.tensor(w["nodeIn1B"]),
        "node_in2.weight": torch.tensor(w["nodeIn2W"]).view(H, H),
        "node_in2.bias": torch.tensor(w["nodeIn2B"]),
        "node_cw1.weight": torch.tensor(w["nodeCW1W"]).view(16, H),
        "node_cw1.bias": torch.tensor(w["nodeCW1B"]),
        "node_cw2.weight": torch.tensor(w["nodeCW2W"]).view(4, 16),
        "node_cw2.bias": torch.tensor(w["nodeCW2B"]),
        "msg_p2c.weight": torch.tensor(w["msgP2cW"]).view(H, 3 * H),
        "msg_p2c.bias": torch.tensor(w["msgP2cB"]),
        "msg_c2p.weight": torch.tensor(w["msgC2pW"]).view(H, 3 * H),
        "msg_c2p.bias": torch.tensor(w["msgC2pB"]),
        "msg_store.weight": torch.tensor(w["msgStoreW"]).view(H, 2 * H),
        "msg_store.bias": torch.tensor(w["msgStoreB"]),
        "node_upd.weight": torch.tensor(w["nodeUpdW"]).view(H, 4 * H),
        "node_upd.bias": torch.tensor(w["nodeUpdB"]),
        "edge_in1.weight": torch.tensor(w["edgeIn1W"]).view(H, w["edgeFeatDim"] + 4),
        "edge_in1.bias": torch.tensor(w["edgeIn1B"]),
        "ctx_head1.weight": torch.tensor(w["ctxHead1W"]).view(24, 3 * H + 9),
        "ctx_head1.bias": torch.tensor(w["ctxHead1B"]),
        "ctx_head2.weight": torch.tensor(w["ctxHead2W"]).view(3, 24),
        "ctx_head2.bias": torch.tensor(w["ctxHead2B"]),
        "dom_head1.weight": torch.tensor(w["domHead1W"]).view(16, 10),
        "dom_head1.bias": torch.tensor(w["domHead1B"]),
        "dom_head2.weight": torch.tensor(w["domHead2W"]).view(1, 16),
        "dom_head2.bias": torch.tensor(w["domHead2B"]),
    }
    if has_adp:
        adp = w["adapter"]
        sd.update({
            "adapter.node_res1.weight": torch.tensor(adp["nodeRes1W"]).view(bdim, H),
            "adapter.node_res1.bias": torch.tensor(adp["nodeRes1B"]),
            "adapter.node_res2.weight": torch.tensor(adp["nodeRes2W"]).view(H, bdim),
            "adapter.node_res2.bias": torch.tensor(adp["nodeRes2B"]),
            "adapter.ctx_scale": torch.tensor(adp["ctxScale"]),
            "adapter.ctx_bias": torch.tensor(adp["ctxBias"]),
            "adapter.dom_bias": torch.tensor([adp.get("domBias", 0.0)]),
        })
    net.load_state_dict(sd, strict=not use_adapter)
    net.eval()
    return net


def compute_calibration_report(probs: np.ndarray, y_strict: np.ndarray, y_noloss: np.ndarray, y_regressed: np.ndarray) -> Dict[str, Any]:
    roc_auc_strict = float(roc_auc_score(y_strict, probs)) if len(np.unique(y_strict)) > 1 else 0.5
    roc_auc_noloss = float(roc_auc_score(y_noloss, probs)) if len(np.unique(y_noloss)) > 1 else 0.5

    # 10-bin reliability diagram
    bins = []
    ece_strict = 0.0
    ece_noloss = 0.0
    n_tot = max(1, len(probs))
    for b in range(10):
        lo = b * 0.1
        hi = (b + 1) * 0.1
        if b < 9:
            mask = (probs >= lo) & (probs < hi)
        else:
            mask = (probs >= lo) & (probs <= hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins.append({
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": 0,
                "meanPred": round((lo + hi) / 2, 4),
                "empStrictRate": None,
                "empNoLossRate": None,
            })
            continue
        mp = float(np.mean(probs[mask]))
        es = float(np.mean(y_strict[mask]))
        en = float(np.mean(y_noloss[mask]))
        ece_strict += (cnt / n_tot) * abs(mp - es)
        ece_noloss += (cnt / n_tot) * abs(mp - en)
        bins.append({
            "bin": f"[{lo:.1f},{hi:.1f}]",
            "count": cnt,
            "meanPred": round(mp, 4),
            "empStrictRate": round(es, 4),
            "empNoLossRate": round(en, 4),
        })

    # Threshold sweep
    thresholds = [0.35, 0.50, 0.65, 0.75, 0.85, 0.90, 0.95]
    sweep = []
    for th in thresholds:
        acc = probs >= th
        acc_cnt = int(np.sum(acc))
        accept_pct = (acc_cnt / n_tot) * 100.0
        prec_strict = float(np.mean(y_strict[acc]) * 100.0) if acc_cnt > 0 else 100.0
        prec_noloss = float(np.mean(y_noloss[acc]) * 100.0) if acc_cnt > 0 else 100.0
        # Regression rate over all queries (fallback prevents regression when probs < th)
        overall_reg_pct = float(np.sum(y_regressed & acc) / n_tot * 100.0)
        cond_reg_pct = float(np.mean(y_regressed[acc]) * 100.0) if acc_cnt > 0 else 0.0
        sweep.append({
            "threshold": th,
            "acceptedCount": acc_cnt,
            "acceptRatePct": round(accept_pct, 1),
            "precisionStrictPct": round(prec_strict, 1),
            "precisionNoLossOrStrictPct": round(prec_noloss, 1),
            "overallRegressionPct": round(overall_reg_pct, 2),
            "acceptedRegressionPct": round(cond_reg_pct, 1),
        })

    return {
        "n": len(probs),
        "posStrictPct": round(float(np.mean(y_strict) * 100.0), 2),
        "posNoLossOrStrictPct": round(float(np.mean(y_noloss) * 100.0), 2),
        "rocAucStrict": round(roc_auc_strict, 4),
        "rocAucNoLossOrStrict": round(roc_auc_noloss, 4),
        "eceStrict": round(ece_strict, 4),
        "eceNoLossOrStrict": round(ece_noloss, 4),
        "reliabilityBins": bins,
        "thresholdSweep": sweep,
    }


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    weights = json.loads((ml_root / "artifacts" / "counterfactual_weights.json").read_text(encoding="utf-8"))
    raw_cf = json.loads((ml_root / "artifacts" / "real_counterfactuals.json").read_text(encoding="utf-8"))
    net = load_net_from_weights(weights)

    # 1. All 15,480 Stage-2 all-pairs dominance labels (up to 600 per query group stored)
    feats_15k, y_strict_15k, y_one10_15k, y_reg_15k = [], [], [], []
    # Also construct deployment-matched predicted-vs-greedy pairs across all 496 enumerated plans
    feats_live, y_strict_live, y_noloss_live, y_reg_live = [], [], [], []

    logits_live_list: List[float] = []
    group_schema_live: List[str] = []

    with torch.no_grad():
        for q in raw_cf["queryGroups"]:
            for d in q["domPairs"]:
                f10 = d["domFeatures10"]
                feats_15k.append(f10)
                sd = int(d["strictDom"])
                o10 = int(d["one10PctNoLoss"])
                y_strict_15k.append(sd)
                y_one10_15k.append(1 if (sd or o10) else 0)
                # Ratio lT/gT > 1.04 and lB/gB > 1.04 indicates regression baseline check (approx via strict reverse)
                y_reg_15k.append(1 if (f10[0] > 1.02 and f10[1] > 1.02 and sd == 0 and o10 == 0) else 0)

            nf = torch.tensor(q["nodeFeats"], dtype=torch.float32)
            ef = torch.tensor(q["edgeFeats"], dtype=torch.float32)
            ep = torch.tensor(q["edgePairs"], dtype=torch.long)
            sp = torch.tensor(q["sameStorePairs"], dtype=torch.long) if q["sameStorePairs"] else torch.zeros((0, 2), dtype=torch.long)
            hn, he, _ = net.encode_graph(nf, ef, ep, sp)
            E = len(ef)
            P = len(q["plans"])
            pm = torch.tensor([p["modeIdx"] for p in q["plans"]], dtype=torch.long)
            pc = torch.tensor([p["parentCtxIdx"] for p in q["plans"]], dtype=torch.long)
            eg = torch.arange(E, dtype=torch.long).unsqueeze(0).expand(P, E)
            fo = net.forward_context_tuples(hn, he, ep, eg.reshape(-1), pc.reshape(-1), pm.reshape(-1)).view(P, E, 3)
            rT = torch.clamp(fo[:, :, 0], -0.35, 0.75) * torch.tensor(q["baseScaleMs"], dtype=torch.float32).unsqueeze(0)
            rB = torch.clamp(fo[:, :, 1], -0.85, 2.0) * torch.tensor(q["baseScaleBytes"], dtype=torch.float32).unsqueeze(0)
            p_ms = torch.clamp(torch.tensor([p["schedBaseMs"] for p in q["plans"]], dtype=torch.float32) + rT.sum(dim=1), min=0.2)
            p_b = torch.clamp(torch.tensor([p["schedBaseBytes"] for p in q["plans"]], dtype=torch.float32) + rB.sum(dim=1), min=64.0)

            gT_real = float(q["greedyRealMs"])
            gB_real = float(q["greedyRealBytes"])
            gm = q["greedyModes"]
            g_prune = sum(1 for m in gm if m == 0) / max(1, E)
            g_spec = sum(1 for m in gm if m == 3) / max(1, E)

            for pi, p in enumerate(q["plans"]):
                lT = max(0.1, float(p_ms[pi].item()))
                lB = max(64.0, float(p_b[pi].item()))
                lp = sum(1 for m in p["modeIdx"] if m == 0) / max(1, E)
                ls = sum(1 for m in p["modeIdx"] if m == 3) / max(1, E)
                feats_live.append([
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
                strict_w = 1 if (r_ms < gT_real * 0.99 and r_b < gB_real * 0.99) else 0
                one10_w = 1 if ((r_ms <= gT_real * 0.90 and r_b <= gB_real * 1.02) or (r_b <= gB_real * 0.90 and r_ms <= gT_real * 1.02)) else 0
                reg = 1 if (gT_real < r_ms * 0.96 and gB_real < r_b * 0.96) else 0
                y_strict_live.append(strict_w)
                y_noloss_live.append(1 if (strict_w or one10_w) else 0)
                y_reg_live.append(reg)
                group_schema_live.append(q["schemaId"])

        p_15k = torch.sigmoid(torch.clamp(net.forward_dominance(torch.tensor(feats_15k, dtype=torch.float32)), -15.0, 15.0)).numpy()
        logits_live = torch.clamp(net.forward_dominance(torch.tensor(feats_live, dtype=torch.float32)), -15.0, 15.0).numpy()
        p_live = 1.0 / (1.0 + np.exp(-logits_live))

    # 2-fold cross-schema Platt scaling (fit on University -> eval Logistics & vice versa)
    schemas_arr = np.array(group_schema_live)
    y_live_arr = np.array(y_strict_live, dtype=np.int32)
    y_nl_arr = np.array(y_noloss_live, dtype=np.int32)
    y_reg_arr = np.array(y_reg_live, dtype=np.int32)
    oof_platt_probs = np.zeros_like(logits_live)
    for held_schema in np.unique(schemas_arr):
        tr_mask = schemas_arr != held_schema
        te_mask = schemas_arr == held_schema
        lr_cal = LogisticRegression(C=10.0)
        lr_cal.fit(logits_live[tr_mask].reshape(-1, 1), y_nl_arr[tr_mask])
        oof_platt_probs[te_mask] = lr_cal.predict_proba(logits_live[te_mask].reshape(-1, 1))[:, 1]

    lr_full = LogisticRegression(C=10.0)
    lr_full.fit(logits_live.reshape(-1, 1), y_nl_arr)
    platt_a = float(lr_full.coef_[0, 0])
    platt_b = float(lr_full.intercept_[0])

    rep_15k = compute_calibration_report(
        p_15k,
        np.array(y_strict_15k, dtype=np.int32),
        np.array(y_one10_15k, dtype=np.int32),
        np.array(y_reg_15k, dtype=np.int32),
    )
    rep_live = compute_calibration_report(p_live, y_live_arr, y_nl_arr, y_reg_arr)
    rep_live_platt = compute_calibration_report(oof_platt_probs, y_live_arr, y_nl_arr, y_reg_arr)

    # Save Platt-calibrated copy of weights (scales domHead2W/B cleanly)
    cal_weights = dict(weights)
    cal_weights["domHead2W"] = [round(float(x * platt_a), 7) for x in weights["domHead2W"]]
    cal_weights["domHead2B"] = [round(float(x * platt_a + platt_b), 7) for x in weights["domHead2B"]]
    with open(ml_root / "artifacts" / "counterfactual_weights_platt.json", "w", encoding="utf-8") as f:
        json.dump(cal_weights, f)

    out = {
        "stage2AllPairs": rep_15k,
        "deploymentPredVsGreedy": rep_live,
        "deploymentOOFPlattCalibrated": rep_live_platt,
        "plattParams": {"a": round(platt_a, 4), "b": round(platt_b, 4)},
    }
    res_dir = ml_root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    with open(res_dir / "dom_calibration.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== Stage-2 All-Pairs DomHead Calibration (n={}) ===".format(rep_15k["n"]))
    print(f"ROC-AUC (Strict): {rep_15k['rocAucStrict']} | ROC-AUC (NoLoss|Strict): {rep_15k['rocAucNoLossOrStrict']} | ECE (Strict): {rep_15k['eceStrict']} | ECE (NoLoss): {rep_15k['eceNoLossOrStrict']}")
    for row in rep_15k["thresholdSweep"]:
        print(f"  th={row['threshold']:.2f} | accept={row['acceptRatePct']:5.1f}% | precStrict={row['precisionStrictPct']:5.1f}% | precNoLoss={row['precisionNoLossOrStrictPct']:5.1f}% | overallRegr={row['overallRegressionPct']:5.2f}%")

    print("\n=== Deployment Predicted-vs-Greedy DomHead Calibration (n={}) ===".format(rep_live["n"]))
    print(f"ROC-AUC (Strict): {rep_live['rocAucStrict']} | ROC-AUC (NoLoss|Strict): {rep_live['rocAucNoLossOrStrict']} | ECE (Strict): {rep_live['eceStrict']} | ECE (NoLoss): {rep_live['eceNoLossOrStrict']}")
    for row in rep_live["thresholdSweep"]:
        print(f"  th={row['threshold']:.2f} | accept={row['acceptRatePct']:5.1f}% | precStrict={row['precisionStrictPct']:5.1f}% | precNoLoss={row['precisionNoLossOrStrictPct']:5.1f}% | overallRegr={row['overallRegressionPct']:5.2f}%")


    print("\n=== OOF Platt-Calibrated Deployment DomHead (n={}) [a={:.3f}, b={:.3f}] ===".format(rep_live_platt["n"], platt_a, platt_b))
    print(f"ROC-AUC (Strict): {rep_live_platt['rocAucStrict']} | ECE (Strict): {rep_live_platt['eceStrict']} -> NoLoss ECE: {rep_live_platt['eceNoLossOrStrict']}")
    for row in rep_live_platt["thresholdSweep"]:
        print(f"  th={row['threshold']:.2f} | accept={row['acceptRatePct']:5.1f}% | precStrict={row['precisionStrictPct']:5.1f}% | precNoLoss={row['precisionNoLossOrStrictPct']:5.1f}% | overallRegr={row['overallRegressionPct']:5.2f}%")


if __name__ == "__main__":
    main()
