# SpanQL Learned Query Planner & Artifact Reproduction Guide (`ml/`)

Source code, heterogeneous multi-store testbed, PyTorch training/calibration pipeline, experiment runners, plots, and LaTeX manuscripts for *"What Makes Learned Query Planning Work: Attribution Symmetry, Counterfactual Density, and Model Capacity"* (PVLDB build in [`paper_vldb/`](paper_vldb/main.tex) and two-column source in [`paper/`](paper/main.tex)).

---

## 1. Repository Layout

| Path | Purpose |
|---|---|
| [`packages/core/src/planner/non-greedy/`](../packages/core/src/planner/non-greedy/) | Pure-TypeScript runtime implementation: `FeatureExtractor` (`30D`/`20D`), `TelemetryProfiler`, `AnalyticalLinearCostModel` / `CounterfactualCostModel`, `searchParetoPlans` (`evaluateEdgeModes`), `SafeGate`, two-tier plan cache + ADWIN, Mahalanobis/Conformal/SNGP OOD gates, and `SW-UCB`/`D-UCB`/`LinUCB` bandits. |
| [`src/`](src/) | PyTorch models (`model.py`: `CounterfactualCostNet`, `11,656` params, `H=24`), multi-schema physical simulator (`sim_generator.py`), Stage-1/Stage-2 counterfactual trainer (`train_counterfactual.py`), 2-fold OOF Platt calibrator (`calibrate_dom_head.py`), and Study A / B / Dense trainers (`train_per_schema_study.py`, `train_dense_per_schema.py`, `train_lambda_dom_gate.py`, `diag_lambda_1e6.py`). |
| [`testbed/`](testbed/) | Instrumented 3-store runtime testbed (`PooledSqliteStore`, `LruCacheStore`, loopback `RealHttpMicroserviceStore`), 4 held-out schemas (`book_author`, `ecommerce`, `clinical`, `social_telemetry`) + 2 Stage-2 calibration schemas (`cal_university`, `cal_logistics`). |
| [`experiments/`](experiments/) | TypeScript runners compiled to `ml/dist/experiments/`: `collection/`, `phases/`, and `study/`. |
| [`results/`](results/) | JSON outputs from every phase and study consumed by [`plots/gen_ml_charts.py`](plots/gen_ml_charts.py). |
| [`artifacts/`](artifacts/) | Pre-trained exported JSON weights (`counterfactual_weights*.json`, `lambda_dom_gate.json`) and `counterfactual_training_summary.json`. Heavy local trace dumps (`real_counterfactuals.json`, `per_schema_study/`, `per_schema_dense/`, `per_schema_models/`) are gitignored and generated locally by Step 3 below. |
| [`plots/`](plots/) | `gen_ml_charts.py` generating `fig1`–`fig14` (`.png` + vector `.pdf`). |
| [`paper_vldb/`](paper_vldb/) | PVLDB submission template (`acmart.cls` v2.19 + `pvldb.sty` + `ACM-Reference-Format.bst`), `main.tex`, `references.bib`, and `main.pdf`. |
| [`paper/`](paper/) | Standard two-column `article` LaTeX manuscript (`main.tex`, `references.bib`, `main.pdf`). |

---

## 2. Prerequisites & Setup

### Runtime & System Requirements
- **Node.js `>= 22.5`** (tested on Node `v24.12.0` — required for built-in `node:sqlite`)
- **Python `>= 3.10`** (tested on Python `3.12.3`)
- **Python packages:** `torch`, `numpy`, `scikit-learn`, `matplotlib` (CUDA optional; CPU execution is supported for both PyTorch training and `gen_ml_charts.py`)
- **LaTeX (optional, for PDF rebuilds):** `pdflatex` and `bibtex` (MiKTeX / TeX Live with `acmart` dependencies such as `libertine`, `inconsolata`, `newtx`, `microtype`, `booktabs`, `enumitem`)

### Install Dependencies & Build Workspaces

Run from the repository root (`spanql/`):

```bash
# Install root workspace dependencies and @spanql/* packages
npm install

# Install ml/ and benchmarks/ local dependencies
npm --prefix ml install
npm --prefix benchmarks install

# Install Python dependencies
pip install torch numpy scikit-learn matplotlib

# Build core packages and verify the full unit test suite (13 suites, 136 tests)
npm run build
npm test -w packages/core

# Compile TypeScript experiment runners and SQLite benchmarks
npm --prefix ml run build
npm --prefix benchmarks run build
```

---

## 3. Fast Verification Path (~2–5 Minutes)

If you want to verify unit tests, re-run evaluation phases using the shipped pre-trained weights in [`artifacts/`](artifacts/), regenerate all 14 figures, and rebuild the PDF without re-running the long Stage-1 pre-training or `16x3` dense trace collection:

```bash
# 1. Unit tests (planning, non-greedy parity, profiler, search, stitching)
npm test -w packages/core

# 2. Phases 0-3D on the 3-store local testbed (writes ml/results/phase*.json)
node ml/dist/experiments/phases/phase0_gatekeeper.js
node ml/dist/experiments/phases/phase1_h1_h4_diagnostics.js
node ml/dist/experiments/phases/phase2_uncertainty_bandits_cache.js
node ml/dist/experiments/phases/phase3_zeroshot_and_shifts.js
node ml/dist/experiments/phases/phase3d_lambda_and_dom.js

# 3. Single-store SQLite 85.9k-row Table-1 & wide-parent 1:N check
node benchmarks/dist/compare-planners.js --size=large
node benchmarks/dist/exp-wide-check.js

# 4. Regenerate all 14 paper charts & compile PVLDB PDF
python ml/plots/gen_ml_charts.py
cd ml/paper_vldb && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

---

## 4. Full End-to-End Reproduction (From Raw Traces & Simulator)

Run all commands from the repository root (`spanql/`).

### Stage A: Real Testbed Trace Collection & Zero-Shot Model Training

```bash
# 1. Sim-to-real fidelity audit (outputs ml/results/sim_fidelity.json)
node ml/dist/experiments/collection/check_sim_fidelity.js

# 2. Collect Stage-2 real counterfactual groups across University & Logistics
#    (writes gitignored ml/artifacts/real_counterfactuals.json)
node ml/dist/experiments/collection/collect_counterfactuals.js

# 3. Stage-1 synthetic pre-training (220 schemas x 20 queries) + Stage-2 calibration
#    Outputs ml/artifacts/counterfactual_weights*.json & counterfactual_training_summary.json
python ml/src/train_counterfactual.py

# 4. 2-fold out-of-sample Platt scaling for SafeGate DomHead
#    Outputs ml/artifacts/counterfactual_weights_platt.json & ml/results/dom_calibration.json
python ml/src/calibrate_dom_head.py

# 5. Optional diagnostic traces / lambda gate helper
node ml/dist/experiments/collection/collect_cal_traces.js
python ml/src/train_lambda_dom_gate.py
```

### Stage B: Multi-Store Phases 0–3D Evaluations

```bash
node ml/dist/experiments/phases/phase0_gatekeeper.js
node ml/dist/experiments/phases/phase1_h1_h4_diagnostics.js
node ml/dist/experiments/phases/phase2_uncertainty_bandits_cache.js
node ml/dist/experiments/phases/phase3_zeroshot_and_shifts.js
node ml/dist/experiments/phases/phase3d_lambda_and_dom.js
```

> **Note:** Setting `ML_RESULTS_DIR` or `ML_ARTIFACTS_DIR` environment variables overrides default output/artifact directories via [`testbed/src/paths.ts`](testbed/src/paths.ts) for isolated A/B runs without overwriting committed files.

### Stage C: Study A/B, Deployment Lifecycle & `16x3` Dense Ablation

> **Runtime note:** `collect_dense_per_schema.js` executes ~2,952–3,576 real SQLite + Redis + HTTP queries per split (~26k executions across all 8 splits) and typically takes **10–15 minutes**.

```bash
# 1. Collect sparse (4x1) and dense (16x3) per-schema traces
node ml/dist/experiments/collection/collect_per_schema_study.js
node ml/dist/experiments/collection/collect_dense_per_schema.js

# 2. Train Study A fresh/replay/adapter models and U8 dense models
python ml/src/train_per_schema_study.py
python ml/src/train_dense_per_schema.py

# 3. Evaluate Study A/B, dense ablation, ADWIN lifecycle, and lambda=1e-6 slice
node ml/dist/experiments/study/eval_per_schema_models.js
node ml/dist/experiments/study/eval_dense_ablation.js
node ml/dist/experiments/study/phase2_lifecycle.js
node ml/dist/experiments/study/diag_1e6_regressions.js
```

### Stage D: Homogeneous Single-Store SQLite Benchmark (`benchmarks/`)

```bash
# Large (85.9k rows) Q1-Q10 Table-1 comparison at 0ms & 2ms RTT
# Writes benchmarks/results/planner-comparison.{json,csv}
node benchmarks/dist/compare-planners.js --size=large

# Wide-parent 1:N SQLite PRUNE_JOIN overfetch check (1,850B org x 10 projects)
node benchmarks/dist/exp-wide-check.js
```

### Stage E: Figures & Paper PDF Builds

```bash
# Regenerate fig1..fig14 (.png and .pdf) into ml/plots/
python ml/plots/gen_ml_charts.py

# Compile PVLDB PDF -> ml/paper_vldb/main.pdf
cd ml/paper_vldb
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cd ../..

# Compile standard two-column PDF -> ml/paper/main.pdf
cd ml/paper
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cd ../..
```

---

## 5. Paper Figure & Table Traceability Map

| Paper Element | Plot File / LaTeX Label | Generating Script(s) | Output JSON / Artifact |
|---|---|---|---|
| Fig. 1 & Table 1 (Gatekeeper & Ceilings) | `fig1_phase0_gatekeeper` (`tab:ceilings`) | `phase0_gatekeeper.js` | `ml/results/phase0_gatekeeper.json` |
| Fig. 2, Fig. 5, Fig. 6, Table 3 ($\lambda$-Sweep & Platt Cal) | `fig6_phase3d_lambda_and_dom_cal`, `fig7_pareto_fronts_by_schema`, `fig8_greedy_window_and_safegate_decomp` (`tab:lambda_sym`) | `phase3d_lambda_and_dom.js`, `calibrate_dom_head.py` | `ml/results/phase3d_results.json`, `dom_calibration.json` |
| Fig. 3 (`Exp 2B`–`2C`: Bandits, Cache, Budget) | `fig3_phase2_mechanisms_and_budget` | `phase2_uncertainty_bandits_cache.js` | `ml/results/phase2_results.json` |
| Fig. 4 (Attribution Ladder & `No-SFMP` Sweep) | `fig14_sfmp_symmetry_ablation` | `phase3d_lambda_and_dom.js`, `eval_per_schema_models.js` | `ml/results/phase3d_results.json`, `phase4_indist_results.json`, `phase5_transfer_results.json` |
| Table 4 & Wide `1:N` Check (SQLite `Large`) | `tab:sqlite` | `benchmarks/dist/compare-planners.js --size=large`, `exp-wide-check.js` | `benchmarks/results/planner-comparison.json` |
| Fig. 7 (`Exp 2A`, `3B`, `3C`: Shifts & OOD Gates) | `fig5_phase3_shifts_and_uncertainty` | `phase2_uncertainty_bandits_cache.js`, `phase3_zeroshot_and_shifts.js` | `ml/results/phase2_results.json`, `phase3_results.json` |
| Fig. 8 & Table 5 (Study A Budget & Cold-Start Cost) | `fig9_training_budget_sweep` (`tab:coldstart`) | `eval_per_schema_models.js` | `ml/results/phase4_indist_results.json`, `phase2_training_cost.json` |
| Fig. 9 (ADWIN Lifecycle `t=0..1200`) | `fig10_deployment_lifecycle` | `phase2_lifecycle.js` | `ml/results/phase2_lifecycle_results.json` |
| Fig. 10 & Table 6 (`16x3` Dense Ablation) | `fig13_dense_counterfactual_ablation` (`tab:studyA_dense`) | `collect_dense_per_schema.js`, `train_dense_per_schema.py`, `eval_dense_ablation.js` | `ml/results/phase5_dense_ablation.json` |
| Fig. 11, Fig. 12, Table 7, Table 8 (Study B & Gaps) | `fig11_transfer_gap_closure`, `fig12_transfer_gap_decomposition` (`tab:finetune`, `tab:gapcorr`) | `eval_per_schema_models.js` | `ml/results/phase5_transfer_results.json` |
| Fig. 13 & Appendix A (H1–H4 Diagnostics) | `fig2_phase1_h1_h4_diagnostics` | `phase1_h1_h4_diagnostics.js` | `ml/results/phase1_diagnostics.json` |
| Fig. 14 & Appendix B (`Exp 3A` & Sim Fidelity) | `fig4_phase3_zeroshot_transfer` | `phase3_zeroshot_and_shifts.js`, `check_sim_fidelity.js` | `ml/results/phase3_results.json`, `sim_fidelity.json` |
