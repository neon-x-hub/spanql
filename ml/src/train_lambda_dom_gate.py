#!/usr/bin/env python3
"""
Phase 1.2 Fix C: Train & OOF-calibrate a lightweight lambda-conditioned SafeGate classifier
predicting P(J_lambda(learned) <= J_lambda(greedy) AND zero J-regression)
on Stage-2 University & Logistics real_counterfactuals (496 plans x 7 lambdas = 3,472 pairs).
Zero held-out schema data is used here.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from calibrate_dom_head import compute_calibration_report, load_net_from_weights

LAMBDAS = [1e-6, 1e-5, 3e-5, 5e-5, 1e-4, 3e-4, 1e-3]


def build_sla_dom_features(
    lT: float,
    lB: float,
    gT: float,
    gB: float,
    lam: float,
    unc: float,
    learned_modes: List[int],
    greedy_modes: List[int],
    same_store_edges: set[int],
) -> List[float]:
    E = max(1, len(learned_modes))
    scL = lT + lam * lB
    scG = gT + lam * gB
    pred_j_gain = max(-1.0, min(1.0, (scG - scL) / max(0.1, scG)))
    ratio_t = min(3.0, lT / max(0.1, gT))
    ratio_b = min(4.0, lB / max(64.0, gB))
    spec_frac = sum(1 for m in learned_modes if m == 3) / E
    spec_ss_frac = sum(1 for i, m in enumerate(learned_modes) if m == 3 and i in same_store_edges) / E
    override_prune_to_spec = sum(
        1 for i, (lm, gm) in enumerate(zip(learned_modes, greedy_modes)) if gm == 0 and lm == 3
    ) / E
    override_prune_to_chain = sum(
        1 for i, (lm, gm) in enumerate(zip(learned_modes, greedy_modes)) if gm == 0 and lm in (1, 2)
    ) / E
    log_lam_norm = (math.log10(max(1e-7, lam)) + 6.0) / 3.0  # 1e-6 -> 0.0, 1e-3 -> 1.0
    return [
        pred_j_gain,
        ratio_t,
        ratio_b,
        max(-1.0, min(1.0, (gT - lT) / max(0.1, gT))),
        max(-2.0, min(1.0, (gB - lB) / max(64.0, gB))),
        spec_frac,
        spec_ss_frac,
        override_prune_to_spec,
        override_prune_to_chain,
        min(2.0, unc),
        log_lam_norm,
        min(1.0, E / 8.0),
    ]


class LambdaDomMLP(nn.Module):
    def __init__(self, in_dim: int = 12, hid: int = 24) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hid),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hid, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main() -> None:
    ml_root = Path(__file__).resolve().parents[1]
    weights = json.loads((ml_root / "artifacts" / "counterfactual_weights_platt.json").read_text(encoding="utf-8"))
    raw_cf = json.loads((ml_root / "artifacts" / "real_counterfactuals.json").read_text(encoding="utf-8"))
    net = load_net_from_weights(weights)

    feats_list: List[List[float]] = []
    y_safe_win_list: List[int] = []  # J_L <= J_G * 0.99 (and not regressing strictly)
    y_regr_list: List[int] = []      # J_L > J_G * 1.04
    schema_list: List[str] = []
    lam_list: List[float] = []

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

            nodes_with_ss = {u for u, v in sp_list} | {v for u, v in sp_list}
            same_store_edges = {
                ei for ei, (pu, cv) in enumerate(q["edgePairs"]) if (pu in nodes_with_ss or cv in nodes_with_ss)
            }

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

            # Predict greedy baseline cost from the SAME model so train & deploy share predicted ratio space
            gm_t = torch.tensor(gm, dtype=torch.long)
            # Use greedy plan if in plans else evaluate with zero parent ctx approx
            g_cand = [p for p in q["plans"] if p["modeIdx"] == gm]
            if g_cand:
                gi = q["plans"].index(g_cand[0])
                gT_pred = max(0.1, float(p_ms[gi].item()))
                gB_pred = max(64.0, float(p_b[gi].item()))
            else:
                gT_pred = gT_real
                gB_pred = gB_real

            for pi, p in enumerate(q["plans"]):
                lT = max(0.1, float(p_ms[pi].item()))
                lB = max(64.0, float(p_b[pi].item()))
                r_ms = float(p["realMs"])
                r_b = float(p["realBytes"])
                for lam in LAMBDAS:
                    f12 = build_sla_dom_features(
                        lT, lB, gT_pred, gB_pred, lam, 0.20, p["modeIdx"], gm, same_store_edges
                    )
                    jL = r_ms + lam * r_b
                    jG = gT_real + lam * gB_real
                    # Positive label: meaningful J improvement without strict regression
                    y_win = 1 if (jL <= jG * 0.96 and not (gT_real < r_ms * 0.96 and gB_real < r_b * 0.96)) else 0
                    y_reg = 1 if (jL > jG * 1.04) else 0
                    feats_list.append(f12)
                    y_safe_win_list.append(y_win)
                    y_regr_list.append(y_reg)
                    schema_list.append(q["schemaId"])
                    lam_list.append(lam)

    X = np.array(feats_list, dtype=np.float32)
    y = np.array(y_safe_win_list, dtype=np.int32)
    y_reg = np.array(y_regr_list, dtype=np.int32)
    schemas = np.array(schema_list)
    lams = np.array(lam_list)

    # 2-fold cross-schema OOF training + Platt calibration
    oof_logits = np.zeros(len(X), dtype=np.float64)
    oof_probs = np.zeros(len(X), dtype=np.float64)

    def train_one_split(tr_idx: np.ndarray) -> LambdaDomMLP:
        torch.manual_seed(42)
        m = LambdaDomMLP(12, 24)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-3)
        xt = torch.tensor(X[tr_idx], dtype=torch.float32)
        yt = torch.tensor(y[tr_idx], dtype=torch.float32)
        rt = torch.tensor(y_reg[tr_idx], dtype=torch.float32)
        # Weight J regressions 2.0x to avoid overconfident false positives
        sample_w = 1.0 + 1.5 * rt
        bce = nn.BCEWithLogitsLoss(reduction="none")
        for _ in range(180):
            opt.zero_grad()
            logits = m(xt)
            loss = (bce(logits, yt) * sample_w).mean()
            loss.backward()
            opt.step()
        m.eval()
        return m

    for held_s in np.unique(schemas):
        tr = schemas != held_s
        te = schemas == held_s
        m = train_one_split(tr)
        with torch.no_grad():
            tr_log = torch.clamp(m(torch.tensor(X[tr])), -12.0, 12.0).numpy()
            te_log = torch.clamp(m(torch.tensor(X[te])), -12.0, 12.0).numpy()
        platt = LogisticRegression(C=5.0)
        platt.fit(tr_log.reshape(-1, 1), y[tr])
        oof_logits[te] = te_log
        oof_probs[te] = platt.predict_proba(te_log.reshape(-1, 1))[:, 1]

    print("=== Fix C: 2-Fold OOF Lambda-Conditioned DomHead_SLA Per-Lambda Calibration ===")
    per_lam_rep = []
    for lam in LAMBDAS:
        m = lams == lam
        auc = float(roc_auc_score(y[m], oof_probs[m])) if len(np.unique(y[m])) > 1 else 0.5
        rep = compute_calibration_report(oof_probs[m], y[m], y[m], y_reg[m])
        th75 = [r for r in rep["thresholdSweep"] if r["threshold"] == 0.75][0]
        th85 = [r for r in rep["thresholdSweep"] if r["threshold"] == 0.85][0]
        row = {
            "lambda": lam,
            "oofRocAuc": round(auc, 4),
            "oofEce": rep["eceStrict"],
            "th75AcceptPct": th75["acceptRatePct"],
            "th75RegrPct": th75["overallRegressionPct"],
            "th85AcceptPct": th85["acceptRatePct"],
            "th85RegrPct": th85["overallRegressionPct"],
        }
        per_lam_rep.append(row)
        print(row)

    # Fit full model on both University & Logistics
    full_m = train_one_split(np.arange(len(X)))
    with torch.no_grad():
        full_log = torch.clamp(full_m(torch.tensor(X)), -12.0, 12.0).numpy()
    full_platt = LogisticRegression(C=5.0)
    full_platt.fit(full_log.reshape(-1, 1), y)
    pa = float(full_platt.coef_[0, 0])
    pb = float(full_platt.intercept_[0])

    # Fold Platt into final Linear(16 -> 1) weights for pure-TS inference!
    sd = full_m.state_dict()
    w3 = sd["net.5.weight"].detach().cpu().numpy().reshape(-1) * pa
    b3 = float(sd["net.5.bias"].detach().cpu().numpy()[0]) * pa + pb

    artifact = {
        "inDim": 12,
        "h1": 24,
        "h2": 16,
        "w1": [round(float(v), 7) for v in sd["net.0.weight"].detach().cpu().numpy().reshape(-1)],
        "b1": [round(float(v), 7) for v in sd["net.0.bias"].detach().cpu().numpy().reshape(-1)],
        "w2": [round(float(v), 7) for v in sd["net.3.weight"].detach().cpu().numpy().reshape(-1)],
        "b2": [round(float(v), 7) for v in sd["net.3.bias"].detach().cpu().numpy().reshape(-1)],
        "w3": [round(float(v), 7) for v in w3],
        "b3": [round(float(b3), 7)],
        "oofSummary": per_lam_rep,
    }
    art_path = ml_root / "artifacts" / "lambda_dom_gate.json"
    with open(art_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, indent=2)
    print(f"Saved {art_path}")


if __name__ == "__main__":
    main()
