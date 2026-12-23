#!/usr/bin/env python3
"""
U8: Counterfactual Density Ablation Trainer.
Trains fresh CounterfactualCostNet models from scratch on dense single-schema logs
(N = 100 queries/schema x up to 16 plans x 3 averaged iterations = ~4,800 executions)
using the exact same training/calibration pipeline as Study A.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

from train_per_schema_study import parse_groups, train_single_budget


def main() -> None:
    ml_dir = Path(__file__).resolve().parent.parent
    dense_dir = ml_dir / "artifacts" / "per_schema_dense"
    schemas = ["book_author", "ecommerce", "clinical", "social_telemetry"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training U8 Dense Per-Schema Models on device={device}...")

    manifest: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for s_idx, sid in enumerate(schemas):
        with open(dense_dir / f"{sid}.json", "r", encoding="utf-8") as f:
            raw = json.load(f)

        for sp_key, sp_name in [("templateSplit", "template_split"), ("filterSplit", "filter_split")]:
            sp = raw[sp_key]
            # Keep all <= 100 query groups (~1600 averaged plans)
            groups = parse_groups(sp["trainGroups"], max_traces=2000)
            w_dict, timings = train_single_budget(
                groups,
                init_weights=None,
                epochs=35,
                lr=1.5e-3,
                device=device,
                seed=700 + s_idx * 17 + (0 if sp_name == "template_split" else 1),
            )
            model_name = f"dense__{sid}__{sp_name}.json"
            with open(dense_dir / model_name, "w", encoding="utf-8") as mf:
                json.dump(w_dict, mf)

            manifest.append({
                "schemaId": sid,
                "label": raw["label"],
                "split": sp_name,
                "numQueries": sp["numQueries"],
                "totalPlans": sp["totalPlans"],
                "totalExecutions": sp["totalExecutions"],
                "totalCfPairs": sp["totalCfPairs"],
                "cfPairsPerQuery": sp["cfPairsPerQuery"],
                "plansPerQuery": sp["plansPerQuery"],
                "collectWallS": sp["collectWallS"],
                "modelFile": model_name,
                "timings": timings,
            })
            print(
                f"  Trained {model_name} | Q={sp['numQueries']} plans={sp['totalPlans']} "
                f"cf/q={sp['cfPairsPerQuery']} trainMs={timings['totalModelMs']:.1f}ms"
            )

    with open(dense_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump({"device": str(device), "manifest": manifest, "totalWallS": round(time.perf_counter() - t0, 2)}, f, indent=2)
    print(f"Saved U8 dense manifest in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
