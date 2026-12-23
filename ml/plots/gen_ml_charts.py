#!/usr/bin/env python3
"""
Generate publication-quality MLSys plots (PDF + 300 DPI PNG) from actual
JSON experiment outputs in ml/results/.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": ["Inter", "Segoe UI", "Poppins", "DejaVu Sans"],
        "mathtext.fontset": "stixsans",
        "font.size": 10,
        "text.color": "#1e293b",
        "axes.labelcolor": "#1e293b",
        "axes.titlecolor": "#0f172a",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "xtick.color": "#475569",
        "ytick.color": "#475569",
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "legend.edgecolor": "#cbd5e1",
        "legend.facecolor": "#ffffff",
        "legend.framealpha": 0.92,
        "legend.fancybox": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#cbd5e1",
        "grid.alpha": 0.42,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "figure.dpi": 150,
    }
)

# Friendly, cohesive, colorblind-conscious modern palette
C_GREEDY = "#64748b"    # Cool Slate
C_HEFT = "#8b5cf6"      # Soft Violet
C_LIN = "#3b82f6"       # Friendly Azure Blue
C_NONLIN = "#14b8a6"    # Fresh Mint Teal
C_SIM = "#f59e0b"       # Warm Amber Honey
C_LEARNED = "#f43f5e"   # Soft Coral Rose
C_LATFIRST = "#f97316"  # Warm Tangerine
C_IOCAPPED = "#10b981"  # Soft Emerald
C_ORACLE = "#1e293b"    # Deep Navy Slate


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(PLOTS_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(PLOTS_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {stem}.png and {stem}.pdf")


def plot_fig1_gatekeeper(p0: dict) -> None:
    summary = p0["summary"]
    queries = p0["perQuery"]
    sweep = p0["lambdaSweep"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.4), gridspec_kw={"width_ratios": [1.0, 1.35, 1.1]})

    # Panel A: Total Workload Latency (Symmetric No-SFMP vs +SFMP) + Strict Pareto Dominance callout
    labels = ["Greedy\n(No-SF)", "Greedy\n(+SF)", "HEFT\n(+SF)", "Anal-Lin\n(+SF)", "Oracle-\nBal", "Oracle-\nLat"]
    vals = [
        summary.get("totGreedyNoStats", summary["totGreedyStats"]),
        summary["totGreedyStats"],
        summary.get("totHeftSf", summary["totHeft"]),
        summary.get("totAnalSf", summary["totAnal"]),
        summary["totOracleBal"],
        summary["totOracleLat"],
    ]
    colors = ["#94a3b8", C_GREEDY, C_HEFT, C_LIN, C_NONLIN, C_ORACLE]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=colors, edgecolor="#222222", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Total Workload Latency (ms)")
    ax1.set_title("(a) Gatekeeper Latency (Sym. SFMP)")
    ax1.set_ylim(0, max(vals) * 1.32)
    for bar, v in zip(bars, vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 4, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax1.annotate(
        f"GO: Strict Dom. {summary['strictParetoDominatedPct']:.1f}%\nLat Gap: {summary['latencyGapPct']:.1f}%",
        xy=(1, vals[1]),
        xytext=(2.3, max(vals) * 1.14),
        fontsize=7.8,
        fontweight="semibold",
        color="#be123c",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff1f2", edgecolor="#fb7185", linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color="#e11d48", lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    # Panel B: Per-Query DB I/O showing W1/W5/W7/W8 1:N overfetch vs Oracle-Bal
    q_short = [q["queryId"].split("_")[0] for q in queries]
    xq = np.arange(len(queries))
    w = 0.27
    g_kb = [q["greedyStatsKB"] for q in queries]
    a_kb = [q.get("analSfKB", q["analyticalKB"]) for q in queries]
    o_kb = [q["oracleBalancedKB"] for q in queries]

    ax2.bar(xq - w, g_kb, width=w, color=C_GREEDY, label="Greedy (+SF)", edgecolor="#222", linewidth=0.5)
    ax2.bar(xq, a_kb, width=w, color=C_LIN, label="Anal-Lin (+SF)", edgecolor="#222", linewidth=0.5)
    ax2.bar(xq + w, o_kb, width=w, color=C_ORACLE, label="Oracle (Balanced)", edgecolor="#222", linewidth=0.5)
    ax2.set_xticks(xq)
    ax2.set_xticklabels(q_short)
    ax2.set_xlabel("Query Template (Book-Author)")
    ax2.set_ylabel("DB I/O Read (KB)")
    ax2.set_title("(b) Per-Query DB I/O (1:N Overfetch)")
    ax2.set_ylim(0, max(max(g_kb), max(a_kb)) * 1.18)
    ax2.legend(loc="upper left", frameon=True, ncol=2, fontsize=7.8)

    # Panel C: Lambda Sensitivity Sweep
    lams = [r["lambda"] for r in sweep]
    w_gaps = [r["weightedGapPct"] for r in sweep]
    l_gaps = [r["latGapPct"] for r in sweep]
    xl = np.arange(len(lams))
    ax3.plot(xl, w_gaps, marker="o", color=C_LEARNED, linewidth=2.2, label="Weighted Cost Gap (%)")
    ax3.plot(xl, l_gaps, marker="s", color=C_LIN, linewidth=2.0, linestyle="--", label="Latency Gap (%)")
    ax3.axhline(15.0, color="#7f8c8d", linestyle=":", linewidth=1.1, label="Weighted GO Thresh (15%)")
    ax3.set_xticks(xl)
    ax3.set_xticklabels([f"{l:.0e}".replace("e-0", "e-") for l in lams], rotation=25, fontsize=8)
    ax3.set_xlabel("I/O Penalty Weight $\\lambda$ (ms/byte)")
    ax3.set_ylabel("Greedy vs. Oracle Gap (%)")
    ax3.set_title("(c) Gatekeeper $\\lambda$-Sensitivity Sweep")
    ax3.legend(loc="upper left", frameon=True, fontsize=7.8)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig1_phase0_gatekeeper")


def plot_fig2_h1_h4(p1: dict) -> None:
    hyps = [
        ("H1_concurrency_contention", "H1:\nConcurrency"),
        ("H2_1n_join_stitch", "H2:\n1:N Join/Stitch"),
        ("H3_correlations", "H3:\nCorrelations"),
        ("H4_cache_coupling", "H4:\nCache Coupling"),
    ]
    by_h = p1["byHypothesis"]
    x = np.arange(len(hyps))
    w = 0.26

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.4), gridspec_kw={"width_ratios": [1.25, 1.25, 0.95]})

    # Panel A: Cost Prediction MAPE (%)
    m_lin = [by_h[k]["linMAPE"] for k, _ in hyps]
    m_non = [by_h[k]["nonLinMAPE"] for k, _ in hyps]
    m_lrn = [by_h[k]["learnedMAPE"] for k, _ in hyps]

    b1 = ax1.bar(x - w, m_lin, width=w, color=C_LIN, label="Analytical-Linear", edgecolor="#222", linewidth=0.5)
    b2 = ax1.bar(x, m_non, width=w, color=C_NONLIN, label="Analytical-NonLinear", edgecolor="#222", linewidth=0.5)
    b3 = ax1.bar(x + w, m_lrn, width=w, color=C_LEARNED, label="CounterfactualNet (Zero-Shot)", edgecolor="#222", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in hyps], fontsize=8.5)
    ax1.set_ylabel("Latency Prediction MAPE (%)")
    ax1.set_title("(a) Prediction MAPE by Hypothesis")
    ax1.set_ylim(0, max(m_lin + m_non + m_lrn) * 1.22)
    ax1.legend(loc="upper right", frameon=True, fontsize=8)
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)

    # Panel B: Latency Comparison across H1-H4
    l_lin = [by_h[k]["linMs"] for k, _ in hyps]
    l_heft = [by_h[k]["heftMs"] for k, _ in hyps]
    l_lrn = [by_h[k]["learnedMs"] for k, _ in hyps]
    l_ora = [by_h[k]["oracleMs"] for k, _ in hyps]
    w4 = 0.19

    ax2.bar(x - 1.5 * w4, l_heft, width=w4, color=C_HEFT, label="HEFT-Analytical", edgecolor="#222", linewidth=0.5)
    ax2.bar(x - 0.5 * w4, l_lin, width=w4, color=C_LIN, label="Analytical-Linear", edgecolor="#222", linewidth=0.5)
    ax2.bar(x + 0.5 * w4, l_lrn, width=w4, color=C_LEARNED, label="CounterfactualNet", edgecolor="#222", linewidth=0.5)
    ax2.bar(x + 1.5 * w4, l_ora, width=w4, color=C_ORACLE, label="Oracle (Balanced)", edgecolor="#222", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in hyps], fontsize=8.5)
    ax2.set_ylabel("Measured Total Latency (ms)")
    ax2.set_title("(b) Execution Latency Across H1-H4")
    ax2.set_ylim(0, max(l_heft + l_lin + l_lrn) * 1.22)
    ax2.legend(loc="upper right", frameon=True, ncol=2, fontsize=7.8)

    # Panel C: Held-Out Extreme H1 (Clinical poolCap=1, httpWorkers=1)
    h1_rows = p1["heldOutH1"]
    xh = np.arange(len(h1_rows))
    wh = 0.25
    b_hl = ax3.bar(xh - wh, [r["linMAPE"] for r in h1_rows], width=wh, color=C_LIN, label="Anal-Lin", edgecolor="#222", linewidth=0.5)
    b_hn = ax3.bar(xh, [r["nonLinMAPE"] for r in h1_rows], width=wh, color=C_NONLIN, label="Anal-NonLin", edgecolor="#222", linewidth=0.5)
    b_hz = ax3.bar(xh + wh, [r["learnedMAPE"] for r in h1_rows], width=wh, color=C_LEARNED, label="CounterfactualNet", edgecolor="#222", linewidth=0.5)
    ax3.set_xticks(xh)
    ax3.set_xticklabels(["W6\n(Branch)", "W9\n(5-Node Chain)"], fontsize=8.5)
    ax3.set_ylabel("Prediction MAPE (%)")
    ax3.set_title("(c) Held-Out H1 (poolCap=1)")
    ax3.set_ylim(0, max([r["linMAPE"] for r in h1_rows] + [r["nonLinMAPE"] for r in h1_rows] + [r["learnedMAPE"] for r in h1_rows]) * 1.34)
    for bars in (b_hl, b_hn, b_hz):
        for bar in bars:
            v = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax3.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig2_phase1_h1_h4_diagnostics")


def plot_fig3_mechanisms(p2: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.4))

    # Panel A: Dynamic Regret Curves under 2 mid-stream drifts
    curves = p2["exp2B"]["regretCurves"]
    steps = np.arange(1, len(curves["sw_ucb"]) + 1)
    style_map = [
        ("sw_ucb", "SW-UCB (Ours)", C_LEARNED, "-", 2.3),
        ("d_ucb", "D-UCB (Ours)", C_NONLIN, "-", 2.0),
        ("lin_ucb", "LinUCB", C_LIN, "-.", 1.8),
        ("none", "No Bandit (Static)", C_GREEDY, "--", 2.0),
    ]
    for key, label, col, ls, lw in style_map:
        ax1.plot(steps, curves[key], label=f"{label} ({curves[key][-1]:.0f})", color=col, linestyle=ls, linewidth=lw)

    ax1.axvline(60, color="#555555", linestyle=":", linewidth=1.2)
    ax1.axvline(120, color="#a93226", linestyle=":", linewidth=1.2)
    ymax = max(max(v) for v in curves.values()) * 1.15
    ax1.text(62, ymax * 0.50, "R2: Flow Shift", fontsize=7.8, color="#444444", ha="left")
    ax1.text(122, ymax * 0.85, "R3: Pool &\nHTTP Spike", fontsize=7.8, color="#a93226", ha="left")
    ax1.set_ylim(0, ymax)
    ax1.set_xlabel("Query Stream Step")
    ax1.set_ylabel("Cumulative Latency Regret (ms)")
    ax1.set_title("(a) Dynamic Bandit Regret Under Drift")
    ax1.legend(loc="upper left", frameon=True, fontsize=8)

    # Panel B: Cache Bucket Granularity & Within-Bucket Staleness Penalty
    cache_rows = p2["exp2C"]["cacheResults"]
    c_labels = ["No\nCache", "Fine\n(0.25)", "Medium\n(0.50)", "Coarse\n(1.00)"]
    hit_rates = [r["hitRatePct"] for r in cache_rows]
    post_hits = [r["postShiftHitMeanMs"] if r["postShiftHitMeanMs"] > 0 else r["meanExecWallMs"] for r in cache_rows]
    fresh_hits = [r["freshHitMeanMs"] for r in cache_rows]
    stale_hits = [r["olderBucketHitMeanMs"] for r in cache_rows]
    xc = np.arange(len(c_labels))

    ax2.bar(xc - 0.17, hit_rates, width=0.32, color=C_LIN, alpha=0.85, label="Cache Hit Rate (%)", edgecolor="#222", linewidth=0.5)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(c_labels)
    ax2.set_ylabel("Cache Hit Rate (%)", color=C_LIN)
    ax2.set_ylim(0, max(hit_rates) * 1.32)
    ax2.set_title("(b) Bucket Width vs. Hit Staleness")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2_r.plot(xc[1:] + 0.17, post_hits[1:], color=C_LEARNED, marker="o", linewidth=2.2, label="Post-Shift Hit Wall (ms)")
    ax2_r.plot(xc[1:] + 0.17, stale_hits[1:], color="#ea580c", marker="^", linestyle="--", linewidth=1.8, label="Older-Bucket Hit (ms)")
    ax2_r.set_ylabel("Hit Execution Latency (ms)", color=C_LEARNED)
    pos_stale = [x for x in stale_hits[1:] if x > 0]
    y_lo = (min(pos_stale) - 2.5) if pos_stale else 6.0
    ax2_r.set_ylim(y_lo, max(post_hits) * 1.25)

    for i, hr in enumerate(hit_rates):
        ax2.text(xc[i] - 0.17, hr + 0.25, f"{hr:.1f}%", ha="center", va="bottom", fontsize=7.5, color="#1d4ed8")
    for i in range(1, len(xc)):
        ax2_r.text(xc[i] + 0.17, post_hits[i] + 0.4, f"{post_hits[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="semibold", color=C_LEARNED)
        if stale_hits[i] > 0:
            ax2_r.text(xc[i] + 0.17, stale_hits[i] - 0.45, f"{stale_hits[i]:.1f}", ha="center", va="top", fontsize=7.4, color="#c2410c")

    lines_1, labels_1 = ax2.get_legend_handles_labels()
    lines_2, labels_2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", frameon=True, fontsize=7.4)

    # Panel C: Gateway Per-Stage Overhead Breakdown vs 1.0 ms Budget
    hb = p2["exp2C"]["hitBreakdown"]
    mb = p2["exp2C"]["missBreakdown"]
    cats = [f"Cache Hit\n(n={hb['samples']})", f"Cache Miss\n(n={mb['samples']})"]
    fe = np.array([hb["featureExtractMs"], mb["featureExtractMs"]])
    cl = np.array([hb["cacheLookupMs"], mb["cacheLookupMs"]])
    mi = np.array([hb["modelInferenceMs"], mb["modelInferenceMs"]])
    sr = np.array([hb["searchMs"], mb["searchMs"]])
    tot = np.array([hb["totalPlanningWithDecodeMs"], mb["totalPlanningWithDecodeMs"]])
    rem = np.maximum(0.0, tot - (fe + cl + mi + sr))

    xg = np.arange(len(cats))
    bw = 0.44
    ax3.bar(xg, rem, bw, label="GNS Decode + Setup", color="#94a3b8")
    ax3.bar(xg, fe, bw, bottom=rem, label="Feature Extract", color="#38bdf8")
    ax3.bar(xg, cl, bw, bottom=rem + fe, label="Plan Cache Lookup", color="#34d399")
    ax3.bar(xg, mi, bw, bottom=rem + fe + cl, label="Factored Inference", color=C_LEARNED)
    ax3.bar(xg, sr, bw, bottom=rem + fe + cl + mi, label="Pareto Search", color="#fbbf24")
    ax3.axhline(1.0, color="#e11d48", linestyle="--", linewidth=1.4, label="1.0 ms SLA Budget")
    ax3.set_xticks(xg)
    ax3.set_xticklabels(cats)
    ax3.set_ylabel("Gateway Planning Latency (ms)")
    ax3.set_title("(c) Node.js Event-Loop Budget Breakdown")
    ax3.set_ylim(0, 1.15)
    for idx_g, tv in enumerate(tot):
        ax3.text(xg[idx_g], tv + 0.03, f"{tv:.3f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax3.legend(loc="upper left", frameon=True, fontsize=7.5)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig3_phase2_mechanisms_and_budget")


def plot_fig4_zeroshot_cross_schema(p3: dict) -> None:
    rows = p3["crossSchemaResults"]
    short_names = ["Book-\nAuthor", "E-Commerce\nOrders", "Clinical\nBiomed", "Social &\nTelemetry"]
    x = np.arange(len(rows))
    w = 0.145

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.5), gridspec_kw={"width_ratios": [1.32, 1.0]})

    series = [
        ("greedyMs", "Greedy (Stats)", C_GREEDY),
        ("heftMs", "HEFT-Analytical", C_HEFT),
        ("analLinMs", "Analytical-Linear", C_LIN),
        ("zeroShotMs", "Zero-Shot (Balanced)", C_LEARNED),
        ("slaLatMs", "Zero-Shot (LatFirst)", C_LATFIRST),
        ("oracleMs", "Oracle (Bal.)", C_ORACLE),
    ]
    data_map = {
        "greedyMs": [r["greedyMs"] for r in rows],
        "heftMs": [r["heftMs"] for r in rows],
        "analLinMs": [r["analLinMs"] for r in rows],
        "zeroShotMs": [r["zeroShotMs"] for r in rows],
        "slaLatMs": [r["slaLatencyFirst"]["ms"] for r in rows],
        "oracleMs": [r["oracleMs"] for r in rows],
    }

    offsets = np.linspace(-2.5 * w, 2.5 * w, len(series))
    for off, (key, label, col) in zip(offsets, series):
        ax1.bar(x + off, data_map[key], width=w, color=col, label=label, edgecolor="#222", linewidth=0.45)

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names)
    ax1.set_ylabel("Workload Latency (ms)")
    ax1.set_title("(a) Cross-Schema Zero-Shot Latency (4 Schemas)")
    ax1.set_ylim(0, max(max(v) for v in data_map.values()) * 1.18)
    ax1.legend(loc="upper left", frameon=True, ncol=2, fontsize=8)

    def norm_mean(vals_fn, base_fn):
        return float(np.mean([vals_fn(r) / base_fn(r) for r in rows]))

    pts = [
        ("Greedy (Stats)", 1.0, 1.0, C_GREEDY, "s"),
        ("HEFT-Analytical", norm_mean(lambda r: r["heftMs"], lambda r: r["greedyMs"]), norm_mean(lambda r: r["heftKB"], lambda r: r["greedyKB"]), C_HEFT, "^"),
        ("Analytical-Linear", norm_mean(lambda r: r["analLinMs"], lambda r: r["greedyMs"]), norm_mean(lambda r: r["analLinKB"], lambda r: r["greedyKB"]), C_LIN, "D"),
        ("Zero-Shot (Balanced)", norm_mean(lambda r: r["zeroShotMs"], lambda r: r["greedyMs"]), norm_mean(lambda r: r["zeroShotKB"], lambda r: r["greedyKB"]), C_LEARNED, "o"),
        ("Zero-Shot (LatFirst)", norm_mean(lambda r: r["slaLatencyFirst"]["ms"], lambda r: r["greedyMs"]), norm_mean(lambda r: r["slaLatencyFirst"]["kb"], lambda r: r["greedyKB"]), C_LATFIRST, "*"),
        ("Zero-Shot (IO-Capped)", norm_mean(lambda r: r["slaIoCapped"]["ms"], lambda r: r["greedyMs"]), norm_mean(lambda r: r["slaIoCapped"]["kb"], lambda r: r["greedyKB"]), C_IOCAPPED, "P"),
        ("Oracle (Balanced)", norm_mean(lambda r: r["oracleMs"], lambda r: r["greedyMs"]), norm_mean(lambda r: r["oracleKB"], lambda r: r["greedyKB"]), C_ORACLE, "X"),
    ]

    # Dynamic well-spaced label offsets
    offsets_map = {
        "Greedy (Stats)": (0.012, -0.10),
        "HEFT-Analytical": (-0.14, -0.10),
        "Analytical-Linear": (-0.02, 0.18),
        "Zero-Shot (Balanced)": (-0.16, 0.14),
        "Zero-Shot (LatFirst)": (0.04, -0.02),
        "Zero-Shot (IO-Capped)": (-0.15, -0.18),
        "Oracle (Balanced)": (-0.01, 0.12),
    }

    xs_all = [p[1] for p in pts]
    ys_all = [p[2] for p in pts]
    for lbl, lx, by, col, mk in pts:
        ms = 150 if mk == "*" else 90
        ax2.scatter([lx], [by], color=col, marker=mk, s=ms, edgecolors="#111", linewidths=0.8, zorder=4)
        dx, dy = offsets_map[lbl]
        ax2.annotate(
            f"{lbl}\n({lx:.2f}x, {by:.2f}x)",
            xy=(lx, by),
            xytext=(lx + dx, by + dy),
            fontsize=7.5,
            color="#222",
            arrowprops=dict(arrowstyle="-", color="#888888", lw=0.7),
        )

    ax2.axvline(1.0, color=C_GREEDY, linestyle=":", linewidth=1.0)
    ax2.axhline(1.0, color=C_GREEDY, linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Mean Normalized Latency (vs. Greedy = 1.0)")
    ax2.set_ylabel("Mean Normalized DB I/O Bytes (vs. Greedy = 1.0)")
    ax2.set_title("(b) SLA Policy Trade-Off Space (Normalized Mean)")
    ax2.set_xlim(min(xs_all) - 0.10, max(xs_all) + 0.14)
    ax2.set_ylim(min(ys_all) - 0.15, max(ys_all) + 0.28)

    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_phase3_zeroshot_transfer")


def plot_fig5_shifts_and_uncertainty(p2: dict, p3: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.3))

    # Panel A: 6-Point Distribution Shift Curve (Raw vs SNGP-Guarded vs Baselines)
    sweep = p3["shiftSweep"]
    reg_labels = [
        f"{r['regime'].split('_')[0]}\n{'in-dist' if 'in_dist' in r['regime'] else r['regime'].split('_')[1]}"
        for r in sweep
    ]
    xs = np.arange(len(sweep))
    ax1.plot(xs, [r["greedyMs"] for r in sweep], marker="s", color=C_GREEDY, linewidth=2.0, label="Greedy (Stats)")
    ax1.plot(xs, [r["analLinMs"] for r in sweep], marker="D", color=C_LIN, linewidth=2.0, label="Analytical-Linear")
    ax1.plot(xs, [r["zeroShotRawMs"] for r in sweep], marker="o", color=C_LEARNED, linewidth=2.1, label="Zero-Shot (Raw)")
    ax1.plot(xs, [r["guardedMs"] for r in sweep], marker="^", color=C_SIM, linewidth=2.2, linestyle="-.", label="Zero-Shot (Guarded)")
    ax1.plot(xs, [r["oracleMs"] for r in sweep], marker="X", color=C_ORACLE, linestyle="--", linewidth=2.0, label="Oracle (Balanced)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(reg_labels, fontsize=8.0)
    ax1.set_ylabel("Workload Latency (ms)")
    ax1.set_title("(a) Distribution-Shift Degradation Curve")
    ax1.legend(loc="upper left", frameon=True, fontsize=7.5)

    # Panel B: Operator-Distribution Shift Ablation
    op = p3["operatorShift"]
    op_labels = ["Analytical-\nLinear", "Eq-Only\nModel", "Full\nModel", "Oracle\n(Bal.)"]
    op_vals = [op["analLinMs"], op["eqOnlyModelMs"], op["fullModelMs"], op["oracleMs"]]
    op_cols = [C_LIN, C_SIM, C_LEARNED, C_ORACLE]
    xo = np.arange(len(op_labels))
    bars = ax2.bar(xo, op_vals, width=0.52, color=op_cols, edgecolor="#222", linewidth=0.6)
    ax2.set_xticks(xo)
    ax2.set_xticklabels(op_labels)
    ax2.set_ylabel("Range + CEL Query Latency (ms)")
    ax2.set_title("(b) Operator-Distribution Shift (Exp 3C)")
    ax2.set_ylim(0, max(op_vals) * 1.22)
    for b, v in zip(bars, op_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Panel C: Epistemic Uncertainty Gate Calibration (Exp 2A)
    unc_rows = p2["exp2A"]
    u_labels = ["SNGP\n(Proto. Dist)", "Conformal\n(Nonconf. Q)", "Mahalanobis\n(L2 Proto.)"]
    xu = np.arange(len(unc_rows))
    uw = 0.34
    in_fa = [r["inDistFalseAbstainPct"] for r in unc_rows]
    ood_a = [r["oodAbstainPct"] for r in unc_rows]
    b_in = ax3.bar(xu - uw / 2, in_fa, width=uw, color=C_NONLIN, label="In-Dist False Abstain (%)", edgecolor="#222", linewidth=0.5)
    b_od = ax3.bar(xu + uw / 2, ood_a, width=uw, color=C_LEARNED, label="OOD Recall / Abstain (%)", edgecolor="#222", linewidth=0.5)
    ax3.set_xticks(xu)
    ax3.set_xticklabels(u_labels)
    ax3.set_ylabel("Abstention Rate (%)")
    ax3.set_title("(c) Uncertainty Gate Calibration (Exp 2A)")
    ax3.set_ylim(0, 124)
    for b, v in zip(b_in, in_fa):
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    for b, v in zip(b_od, ood_a):
        ax3.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax3.legend(loc="upper center", frameon=True, ncol=2, fontsize=7.8)

    fig.tight_layout(w_pad=2.0)
    save_fig(fig, "fig5_phase3_shifts_and_uncertainty")


def plot_fig6_lambda_and_dom_cal(p3d: dict, dom: dict) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.8, 4.4), gridspec_kw={"width_ratios": [1.1, 1.15, 1.05]})

    # Panel A: Per-Schema Pareto Hypervolume (HV / HV_Oracle)
    schemas = p3d["perSchemaResults"]
    s_names = ["Book-\nAuthor", "E-Commerce\nOrders", "Clinical\nBiomed", "Social &\nTelemetry"]
    xs = np.arange(len(schemas))
    w = 0.25
    hv_g = [s["meanGreedyHVNorm"] for s in schemas]
    hv_a = [s["meanAnalHVNorm"] for s in schemas]
    hv_z = [s["meanZeroShotHVNorm"] for s in schemas]

    bg = ax1.bar(xs - w, hv_g, width=w, color=C_GREEDY, label="Greedy (Stats)", edgecolor="#222", linewidth=0.5)
    ba = ax1.bar(xs, hv_a, width=w, color=C_LIN, label=r"Analytical-Linear ($\lambda$)", edgecolor="#222", linewidth=0.5)
    bz = ax1.bar(xs + w, hv_z, width=w, color=C_LEARNED, label=r"Zero-Shot ($\lambda$-Sweep)", edgecolor="#222", linewidth=0.5)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(s_names, fontsize=8.5)
    ax1.set_ylabel("Normalized Pareto Hypervolume (vs. Oracle = 1.0)")
    ax1.set_title("(a) Cross-Schema Pareto Hypervolume")
    ax1.set_ylim(0, 1.06)
    ax1.legend(loc="lower right", frameon=True, fontsize=7.8)
    for bar, s in zip(bz, schemas):
        v = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            v + 0.015,
            f"{v:.2f}\n(+{s['hvGainOverGreedyPct']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color="#a93226",
        )

    # Panel B: 4-Schema Aggregate Weighted Cost Ratio J(lam) / J_Oracle(lam)
    agg = p3d["aggLambdaSummary"]
    lams = [r["lambda"] for r in agg]
    xl = np.arange(len(lams))
    rg = [r["greedyTotalJ"] / r["oracleTotalJ"] for r in agg]
    ra = [r["analLinTotalJ"] / r["oracleTotalJ"] for r in agg]
    rz = [r["zeroShotTotalJ"] / r["oracleTotalJ"] for r in agg]

    ax2.plot(xl, rg, marker="s", color=C_GREEDY, linewidth=2.1, label="Greedy (Stats)")
    ax2.plot(xl, ra, marker="D", color=C_LIN, linewidth=2.0, linestyle="--", label=r"Analytical-Linear ($\lambda$)")
    ax2.plot(xl, rz, marker="o", color=C_LEARNED, linewidth=2.2, label=r"Zero-Shot ($\lambda$-Sweep)")
    ax2.axhline(1.0, color=C_ORACLE, linestyle=":", linewidth=1.2, label="Oracle ($J_\\lambda / J_O = 1.0$)")
    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"{l:.0e}".replace("e-0", "e-") for l in lams], rotation=25, fontsize=8.2)
    ax2.set_xlabel("I/O Penalty Weight $\\lambda$ (ms/byte)")
    ax2.set_ylabel("Weighted Cost Ratio $J_\\lambda / J_\\lambda^{\\mathrm{Oracle}}$")
    ax2.set_title("(b) Aggregate Cross-Schema $\\lambda$-Sweep")
    ax2.set_ylim(0.92, max(max(rg), max(ra), max(rz)) * 1.08)
    ax2.legend(loc="upper left", frameon=True, fontsize=7.8)

    # Panel C: DomHead Reliability Diagram (Pre-Platt vs OOF Platt-Calibrated)
    raw_bins = dom["deploymentPredVsGreedy"]["reliabilityBins"]
    platt_bins = dom["deploymentOOFPlattCalibrated"]["reliabilityBins"]

    rx = [b["meanPred"] for b in raw_bins if b["empNoLossRate"] is not None]
    ry = [b["empNoLossRate"] for b in raw_bins if b["empNoLossRate"] is not None]
    px = [b["meanPred"] for b in platt_bins if b["empNoLossRate"] is not None]
    py = [b["empNoLossRate"] for b in platt_bins if b["empNoLossRate"] is not None]

    ax3.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1.1, label="Perfect Calibration")
    ax3.plot(rx, ry, marker="s", color=C_LIN, linewidth=1.8, linestyle="-.", label=f"Raw DomHead (ECE={dom['deploymentPredVsGreedy']['eceNoLossOrStrict']:.3f})")
    ax3.plot(px, py, marker="o", color=C_LEARNED, linewidth=2.2, label=f"OOF Platt (ECE={dom['deploymentOOFPlattCalibrated']['eceNoLossOrStrict']:.3f})")
    ax3.set_xlim(-0.02, 1.02)
    ax3.set_ylim(-0.02, 1.05)
    ax3.set_xlabel("Predicted Dominance Probability $P(\\mathrm{dom})$")
    ax3.set_ylabel("Empirical Non-Regressing Rate")
    oof_auc = dom["deploymentOOFPlattCalibrated"]["rocAucStrict"]
    sg_res = p3d.get("safeGateResults", [])
    max_regr = max((r.get("platt95RegrPct", 0.0) for r in sg_res), default=0.0)
    ax3.set_title(f"(c) DomHead Reliability (AUC = {oof_auc:.3f})")
    ax3.text(
        0.04,
        0.68,
        f"OOF AUC: {oof_auc:.3f}\nth >= 0.95 SafeGate:\n{max_regr:.1f}% Regr. (4/4 schemas)",
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffbeb", edgecolor="#f59e0b", linewidth=0.8),
    )
    ax3.legend(loc="lower right", frameon=True, fontsize=7.6)

    fig.tight_layout(w_pad=1.9)
    save_fig(fig, "fig6_phase3d_lambda_and_dom_cal")


def plot_fig7_pareto_fronts(p3d: dict) -> None:
    """2x2 per-schema empirical Pareto frontiers: Oracle curve, ZeroShot(lam), SafeGate-SLA(lam), Anal-Lin(lam), Greedy (★), HEFT (◆)."""
    schemas = p3d["perSchemaResults"]
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    axes_flat = axes.flatten()

    for idx, (ax, s) in enumerate(zip(axes_flat, schemas)):
        dense = s["oracleDenseCurve"]
        by_l = s["byLambda"]

        # Smooth dense empirical Oracle frontier (monotone non-dominated envelope across workload sums)
        ora_ms = [p["ms"] for p in dense]
        ora_kb = [p["kb"] for p in dense]
        ax.plot(ora_ms, ora_kb, color=C_ORACLE, linewidth=2.2, label="Oracle Pareto Envelope")
        ax.scatter(
            [r["oracleMs"] for r in by_l],
            [r["oracleKB"] for r in by_l],
            color=C_ORACLE,
            s=30,
            zorder=4,
        )

        # ZeroShot(lambda)
        zs_ms = [r["zeroShotMs"] for r in by_l]
        zs_kb = [r["zeroShotKB"] for r in by_l]
        ax.plot(zs_ms, zs_kb, marker="o", markersize=5.2, color=C_LEARNED, linewidth=1.9, label=r"Zero-Shot ($\lambda$-Sweep)", zorder=5)

        # SafeGate-SLA(lambda)
        sg_ms = [r["safeSlaMs"] for r in by_l]
        sg_kb = [r["safeSlaKB"] for r in by_l]
        ax.plot(sg_ms, sg_kb, marker="^", markersize=5.5, color=C_HEFT, linewidth=1.9, linestyle="-.", label=r"SafeGate-SLA ($\lambda$)", zorder=6)

        # Analytical-Linear(lambda)
        al_ms = [r["analLinMs"] for r in by_l]
        al_kb = [r["analLinKB"] for r in by_l]
        ax.plot(al_ms, al_kb, marker="D", markersize=4.2, color=C_LIN, linewidth=1.5, linestyle="--", alpha=0.85, label=r"Analytical-Linear ($\lambda$)")

        # Single static points: Greedy & HEFT
        g_ms = by_l[0]["greedyMs"]
        g_kb = by_l[0]["greedyKB"]
        h_ms = by_l[0]["heftMs"]
        h_kb = by_l[0]["heftKB"]
        ax.scatter([g_ms], [g_kb], marker="*", s=190, color=C_GREEDY, edgecolor="#111111", linewidth=0.8, zorder=8, label="Greedy (Fixed Point)")
        ax.scatter([h_ms], [h_kb], marker="P", s=85, color=C_HEFT, edgecolor="#111111", linewidth=0.7, zorder=7, label="HEFT (Fixed Point)")

        # Annotate endpoints of ZeroShot trajectory cleanly
        off_lo = (-28, 6) if s["schemaId"] == "clinical" else ((6, 4) if s["schemaId"] == "book_author" else (4, 5))
        ax.annotate(r"$\lambda=10^{-6}$", (zs_ms[0], zs_kb[0]), textcoords="offset points", xytext=off_lo, fontsize=7.0, color=C_LEARNED)
        ax.annotate(r"$\lambda=10^{-3}$", (zs_ms[-1], zs_kb[-1]), textcoords="offset points", xytext=(5, -8), fontsize=7.0, color=C_LEARNED)

        panel_tag = chr(ord("a") + idx)
        ax.set_title(f"({panel_tag}) {s['label']} (HV Gain: +{s['hvGainOverGreedyPct']:.1f}%)")
        ax.set_xlabel("Total Workload Latency (ms)")
        ax.set_ylabel("Total DB I/O (KB)")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=True, fontsize=8.0, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.92], h_pad=2.0, w_pad=1.8)
    save_fig(fig, "fig7_pareto_fronts_by_schema")


def plot_fig8_greedy_window_and_safegate(p3d: dict) -> None:
    """1x3 summary: Greedy near-optimal window + Greedy-4T vs ZeroShot, SafeGate-SLA per-lambda decomposition, and schema diversity audit."""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.1))

    # Panel A: Greedy Near-Optimal Window over dense lambda in [1e-7, 1e-2]
    win = p3d["greedyWindowCurve"]
    agg = p3d["aggLambdaSummary"]
    summary = p3d["greedyNearOptimalWindowSummary"]

    wlams = np.array([p["lambda"] for p in win])
    g_exc = np.array([p["greedyExcessOverOraclePct"] for p in win])
    zfix_exc = np.array([p["zsFixedExcessOverOraclePct"] for p in win])

    ax1.semilogx(wlams, g_exc, color=C_GREEDY, linewidth=2.3, label="Greedy (Fixed Point)")
    ax1.semilogx(wlams, zfix_exc, color="#7f8c8d", linewidth=1.6, linestyle=":", label=r"Zero-Shot (Fixed $\lambda=5\times10^{-5}$)")

    # Shade narrow <= +5 pts near-optimal window
    w_lams = summary["within5PtsOfMinLambdas"]
    ax1.axvspan(min(w_lams), max(w_lams), color="#fef5e7", alpha=0.85, zorder=0, label=f"Greedy <= +5pp Window")
    ax1.axvline(summary["bestLambda"], color=C_GREEDY, linestyle="--", linewidth=1.0, alpha=0.7)

    # Overlay discrete 7-lambda points for ZeroShot(lam), SafeGate-SLA, Greedy-4T, Anal-Lin
    dlams = np.array([r["lambda"] for r in agg])
    zs_exc = [((r["zeroShotTotalJ"] - r["oracleTotalJ"]) / r["oracleTotalJ"]) * 100 for r in agg]
    sla_exc = [((r["safeSlaTotalJ"] - r["oracleTotalJ"]) / r["oracleTotalJ"]) * 100 for r in agg]
    g4t_exc = [((r["greedy3TplTotalJ"] - r["oracleTotalJ"]) / r["oracleTotalJ"]) * 100 for r in agg]
    ana_exc = [((r["analLinTotalJ"] - r["oracleTotalJ"]) / r["oracleTotalJ"]) * 100 for r in agg]

    ax1.semilogx(dlams, zs_exc, marker="o", markersize=4.8, color=C_LEARNED, linewidth=1.9, label=r"Zero-Shot ($\lambda$)")
    ax1.semilogx(dlams, sla_exc, marker="^", markersize=5.0, color=C_HEFT, linewidth=2.0, linestyle="-.", label=r"SafeGate-SLA ($\lambda$)")
    ax1.semilogx(dlams, g4t_exc, marker="x", markersize=5.5, color=C_LATFIRST, linewidth=1.5, linestyle="--", label=r"Greedy-3Tpl ($\lambda$-Tuned)")
    ax1.semilogx(dlams, ana_exc, marker="D", markersize=4.0, color=C_LIN, linewidth=1.4, linestyle="--", alpha=0.85, label=r"Analytical-Lin ($\lambda$)")

    ax1.set_xlabel(r"I/O Penalty Weight $\lambda$ (ms/byte, log scale)")
    ax1.set_ylabel("Excess Weighted Cost vs Oracle (%)")
    ax1.set_title("(a) Greedy Near-Optimal Window & Ablations")
    ax1.set_ylim(5, max(max(g_exc), max(zs_exc), max(ana_exc), max(g4t_exc)) * 1.12)
    ax1.legend(loc="upper left", frameon=True, fontsize=6.5, ncol=1)

    # Panel B: SafeGate-SLA Per-Lambda Decomposition
    sg = p3d["safeGateByLambdaSummary"]
    xl = np.arange(len(sg))
    dep_rate = [r["slaDeployRatePct"] for r in sg]
    imp_dep = [r["slaImproveOnDeployedPct"] if r["slaImproveOnDeployedPct"] is not None else 0.0 for r in sg]
    ovr_win = [r["slaOverallVsGreedyPct"] for r in sg]
    zs_win = [r["zeroShotVsGreedyWinPct"] for r in agg]

    ax2.bar(xl - 0.17, dep_rate, width=0.34, color="#ddd6fe", edgecolor="#7c3aed", linewidth=0.65, label="SafeGate Deploy Rate (%)")
    ax2.bar(xl + 0.17, imp_dep, width=0.34, color="#8b5cf6", edgecolor="#5b21b6", linewidth=0.65, label="Gain on Deployed (%)")
    ax2.plot(xl, ovr_win, marker="^", markersize=5.5, color="#059669", linewidth=2.1, label="SafeGate-SLA Overall Gain (%)")
    ax2.plot(xl, zs_win, marker="o", markersize=4.5, color=C_LEARNED, linewidth=1.6, linestyle="--", label="Raw Zero-Shot Overall (%)")
    ax2.axhline(0, color="#475569", linewidth=0.9)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"{r['lambda']:.0e}".replace("e-0", "e-") for r in sg], rotation=25, fontsize=8.0)
    ax2.set_xlabel(r"I/O Penalty Weight $\lambda$ (ms/byte)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title(r"(b) SafeGate-SLA Deployment Decomposition")
    ax2.set_ylim(-10, max(68.0, max(dep_rate + imp_dep) + 18.0))
    ax2.legend(loc="upper left", frameon=True, ncol=2, fontsize=6.4)

    # Panel C: Per-Schema Pareto Diversity Audit (Why E-Commerce Is Tighter)
    schemas = p3d["perSchemaResults"]
    s_names = ["Book-\nAuthor", "E-Commerce\nOrders", "Clinical\nBiomed", "Social &\nTelemetry"]
    xs = np.arange(len(schemas))
    w = 0.22
    ora_front = [s["diversityAudit"]["meanOracleFrontSize"] for s in schemas]
    ora_dist = [s["meanDistinctOraPointsPerQuery"] for s in schemas]
    zs_dist = [s["meanDistinctZSPointsPerQuery"] for s in schemas]
    sla_dist = [s["meanDistinctSafeSlaPointsPerQuery"] for s in schemas]

    ax3.bar(xs - 1.5 * w, ora_front, width=w, color=C_ORACLE, label="Mean Oracle Front Size", edgecolor="#334155", linewidth=0.5)
    ax3.bar(xs - 0.5 * w, ora_dist, width=w, color="#5eead4", label=r"Distinct Oracle ($\lambda$)", edgecolor="#334155", linewidth=0.5)
    ax3.bar(xs + 0.5 * w, zs_dist, width=w, color=C_LEARNED, label=r"Distinct ZeroShot ($\lambda$)", edgecolor="#334155", linewidth=0.5)
    ax3.bar(xs + 1.5 * w, sla_dist, width=w, color=C_HEFT, label=r"Distinct SafeGate ($\lambda$)", edgecolor="#334155", linewidth=0.5)
    ax3.set_xticks(xs)
    ax3.set_xticklabels(s_names, fontsize=8.2)
    ax3.set_ylabel("Mean Points per Query")
    ax3.set_title("(c) Pareto Front & Mode Diversity Audit")
    ax3.set_ylim(0, max(ora_front) * 1.25)
    ax3.legend(loc="upper right", frameon=True, fontsize=6.9)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig8_greedy_window_and_safegate_decomp")


SCHEMA_COLORS = {
    "book_author": "#f43f5e",
    "ecommerce": "#3b82f6",
    "clinical": "#14b8a6",
    "social_telemetry": "#8b5cf6",
}
SCHEMA_LABELS = {
    "book_author": "Book-Author",
    "ecommerce": "E-Commerce",
    "clinical": "Clinical Biomed",
    "social_telemetry": "Social & Telemetry",
}


def plot_fig9_training_budget_sweep(p4: dict, p5: dict) -> None:
    """2 panels (template_split, filter_split): Fresh per-schema SafeGate Hypervolume vs N_train with ZeroShot ref."""
    rows = p4["trainingBudgetSweep"]
    zs_rows = [r for r in p5["fineTuneSweep"] if r["kind"] == "zeroshot"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), sharey=True)

    for ax, split, title in [
        (ax1, "template_split", "(a) Strict Template-Level Split (Unseen Structures)"),
        (ax2, "filter_split", "(b) Realistic Filter-Value Split (Unseen Constants)"),
    ]:
        ax.axhline(0.95, color=C_ORACLE, linestyle="--", linewidth=1.2, label="95% Oracle Target")
        ax.axhline(1.00, color="#2c3e50", linestyle=":", linewidth=1.0, alpha=0.6)
        for sid, col in SCHEMA_COLORS.items():
            sub = sorted([r for r in rows if r["schemaId"] == sid and r["split"] == split], key=lambda x: x["budget"])
            xs = [r["budget"] for r in sub]
            ys = [r["hvSafeNorm"] for r in sub]
            zs = [r["hvSafeNorm"] for r in zs_rows if r["schemaId"] == sid and r["split"] == split]
            ax.semilogx(xs, ys, marker="o", linewidth=2.0, markersize=5.2, color=col, label=SCHEMA_LABELS[sid])
            if zs:
                ax.scatter([18], [zs[0]], marker="D", s=45, color=col, edgecolor="#111", zorder=6)

        ax.set_xticks([20, 50, 100, 200, 400, 500, 800])
        ax.set_xticklabels(["20", "50", "100", "200", "400", "500", "800"], fontsize=8.3)
        ax.set_xlabel(r"Per-Schema Training Budget $N_{\mathrm{train}}$ (Real Traces, log scale)")
        ax.set_title(title)
        ax.set_ylim(0.58, 1.04)
    ax1.set_ylabel("SafeGate-SLA Pareto Hypervolume (Oracle = 1.0)")
    ax1.legend(loc="lower right", frameon=True, fontsize=7.6)
    ax2.text(19, 0.61, "Diamonds (◆) at x=18 show ZeroShot (N=0) SafeGate HV", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", facecolor="#f4f6f7", edgecolor="#bdc3c7"))

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig9_training_budget_sweep")


def plot_fig10_deployment_lifecycle(lc: dict) -> None:
    """Dual-axis deployment lifecycle curve (t=0..1200) averaged across 4 schemas + individual HV bands."""
    lifecycles = lc["lifecycles"]
    ts = [p["t"] for p in lifecycles[0]["timeline"]]
    # Use categorical stage x-positions so compressed drift recovery region [1000..1100] is legible
    xs = np.arange(len(ts))
    x_labels = [f"t={t}" for t in ts]

    fig, ax1 = plt.subplots(figsize=(10.5, 4.4))
    ax2 = ax1.twinx()

    hv_mat = np.array([[p["hvNorm"] for p in s["timeline"]] for s in lifecycles])
    dep_mat = np.array([[p["deployRatePct"] for p in s["timeline"]] for s in lifecycles])
    reg_mat = np.array([[p["regrStrictPct"] for p in s["timeline"]] for s in lifecycles])

    mean_hv = hv_mat.mean(axis=0)
    min_hv = hv_mat.min(axis=0)
    max_hv = hv_mat.max(axis=0)
    mean_dep = dep_mat.mean(axis=0)
    mean_reg = reg_mat.mean(axis=0)

    ax1.fill_between(xs, min_hv, max_hv, color="#a7f3d0", alpha=0.45, label="Min-Max HV Range (4 Schemas)")
    l1, = ax1.plot(xs, mean_hv, marker="o", linewidth=2.4, color=C_ORACLE, label="Mean Normalized HV (Left)")
    ax1.axhline(0.90, color=C_ORACLE, linestyle=":", linewidth=1.1, alpha=0.7)

    l2, = ax2.plot(xs, mean_dep, marker="s", linewidth=2.1, linestyle="--", color=C_HEFT, label="SafeGate Deploy Rate % (Right)")
    l3, = ax2.plot(xs, mean_reg, marker="^", linewidth=1.7, linestyle="-.", color=C_LEARNED, label="Mean Strict Regression % (Right)")

    # Vertical event markers
    drift_idx = ts.index(1000)
    rec_idx = ts.index(1100)
    adw_vals = [s.get("adwinDetectionQueries", 10) for s in lifecycles]
    ax1.axvspan(drift_idx - 0.15, rec_idx - 0.15, color="#ffedd5", alpha=0.7, zorder=0)
    ax1.text(
        drift_idx + 0.08,
        0.96,
        f"Drift Injected\nADWIN ({min(adw_vals)}-{max(adw_vals)}q)\n+ 100q Retrain",
        fontsize=7.6,
        color="#c2410c",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#fff7ed", edgecolor="#f97316"),
    )

    ax1.set_xticks(xs)
    ax1.set_xticklabels(x_labels, rotation=22, fontsize=8.2)
    ax1.set_ylabel("Pareto Hypervolume (Normalized to Current Oracle)")
    ax2.set_ylabel("Rate (%)")
    ax1.set_ylim(0.45, 1.05)
    ax2.set_ylim(-3, 72)
    ax1.set_title("Deployment Lifecycle: Cold Start -> Saturation (N=500) -> ADWIN Drift Recovery")

    lines = [l1, l2, l3]
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="upper left", frameon=True, fontsize=8.0)

    fig.tight_layout()
    save_fig(fig, "fig10_deployment_lifecycle")


def plot_fig11_transfer_gap_closure(p4: dict, p5: dict) -> None:
    """2 panels (template_split, filter_split): Fine-tuning curves N_fine in {0, 5, 10, 25, 50, 100, 200} vs Full N=800."""
    ft_rows = p5["fineTuneSweep"]
    fresh_rows = p4["trainingBudgetSweep"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.3), sharey=True)

    for ax, split, title in [
        (ax1, "template_split", "(a) Transfer Closure: Template-Level Split"),
        (ax2, "filter_split", "(b) Transfer Closure: Filter-Value Split"),
    ]:
        ax.axhline(1.00, color=C_ORACLE, linestyle=":", linewidth=1.1, label="Empirical Oracle (1.0)")
        for sid, col in SCHEMA_COLORS.items():
            sub = sorted([r for r in ft_rows if r["schemaId"] == sid and r["split"] == split], key=lambda x: x["budget"])
            xs = [0 if r["budget"] == 0 else r["budget"] for r in sub]
            xp = [2 if x == 0 else x for x in xs]
            ys = [r["hvNorm"] for r in sub]
            ax.semilogx(xp, ys, marker="o", linewidth=2.0, markersize=5.2, color=col, label=f"{SCHEMA_LABELS[sid]}")
            f800 = [r["hvNorm"] for r in fresh_rows if r["schemaId"] == sid and r["split"] == split and r["budget"] == 800]
            if f800:
                ax.scatter([280], [f800[0]], marker="X", s=65, color=col, edgecolor="#111", zorder=6)

        ax.set_xticks([2, 5, 10, 25, 50, 100, 200, 280])
        ax.set_xticklabels(["0\n(ZS)", "5", "10", "25", "50", "100", "200", "N=800\nFresh"], fontsize=7.8)
        ax.set_xlabel(r"Target-Schema Fine-Tuning Queries $N_{\mathrm{fine}}$ (log scale)")
        ax.set_title(title)
        ax.set_ylim(0.50, 1.04)
    ax1.set_ylabel("Raw Pareto Hypervolume (Oracle = 1.0)")
    ax1.legend(loc="lower left", frameon=True, fontsize=7.6)
    ax2.text(2.4, 0.54, "Markers (X) at right show Pure Fresh N=800 (Section A)", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", facecolor="#f4f6f7", edgecolor="#bdc3c7"))

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig11_transfer_gap_closure")


def plot_fig12_transfer_gap_decomposition(p5: dict) -> None:
    """2x2 scatter correlation of structural, latency, selectivity/I-O, and DomHead calibration errors vs Transfer Gap."""
    rows = p5["transferGapDecomposition"]
    corrs = p5["gapCorrelations"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    specs = [
        ("domCalibrationError", corrs["domCalibrationErrorR"], "ZeroShot DomHead Calibration Error", "(a) DomHead Miscalibration"),
        ("latencyCurveMapePct", corrs["latencyCurveMapeR"], "ZeroShot Latency MAPE (%)", "(b) Latency Curve Mismatch"),
        ("structuralMismatchSngpDist", corrs["structuralMismatchR"], "Mean SNGP Prototype Distance", "(c) Structural Topology Distance"),
        ("selectivityWidthMapePct", corrs["selectivityWidthMapeR"], "DB I/O (Selectivity x Width) MAPE (%)", "(d) Selectivity/Width Mismatch"),
    ]
    ys = [r["transferGapHV"] for r in rows]

    for ax, (field, rval, xlabel, title) in zip(axes.flatten(), specs):
        xs = [r[field] for r in rows]
        for row in rows:
            col = SCHEMA_COLORS[row["schemaId"]]
            mk = "o" if row["split"] == "template_split" else "^"
            ax.scatter(row[field], row["transferGapHV"], color=col, marker=mk, s=75, edgecolor="#111", linewidth=0.7, zorder=5)
        if len(xs) >= 2 and np.std(xs) > 1e-9:
            m, b = np.polyfit(xs, ys, 1)
            xline = np.linspace(min(xs), max(xs), 40)
            ax.plot(xline, m * xline + b, linestyle="--", color="#555555", linewidth=1.3)
        ax.axhline(0.0, color="#999999", linestyle=":", linewidth=1.0)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Transfer Gap HV (Full800 - ZeroShot)")
        ax.set_title(f"{title} (r = {rval:+.3f})")

    # Build clean unified legend on top
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=col, markeredgecolor="#111", markersize=7.5, label=SCHEMA_LABELS[sid]) for sid, col in SCHEMA_COLORS.items()]
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor="#777", markeredgecolor="#111", markersize=7, label="Template Split (o)"))
    handles.append(Line2D([0], [0], marker="^", color="w", markerfacecolor="#777", markeredgecolor="#111", markersize=7, label="Filter Split (^)"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=True, fontsize=8.0, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.92], h_pad=2.0, w_pad=1.8)
    save_fig(fig, "fig12_transfer_gap_decomposition")


def plot_fig13_dense_ablation(p5_dense: dict) -> None:
    """Two-panel visualization of U8 Counterfactual Density Ablation: per-split HV and mean density/diversity ladder."""
    rows = p5_dense["rows"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.55, 1.0]})

    short_labels = []
    for r in rows:
        sp_tag = "Tmpl" if r["split"] == "template_split" else "Filt"
        sc_tag = {"book_author": "Book", "ecommerce": "ECom", "clinical": "Clin", "social_telemetry": "Soc"}[r["schemaId"]]
        short_labels.append(f"{sc_tag}\n({sp_tag})")

    x = np.arange(len(rows))
    w = 0.26
    zs_safe = [r["zeroShotHvSafe"] for r in rows]
    sp800_safe = [r["sparse800HvSafe"] for r in rows]
    den_safe = [r["denseHvSafe"] for r in rows]

    b1 = ax1.bar(x - w, sp800_safe, w, label=f"Sparse Fresh N=800 (4x1, ~{np.mean([r['sparseCfPerQ'] for r in rows]):.1f} cf/q)", color="#94a3b8", edgecolor="#475569", linewidth=0.55)
    b2 = ax1.bar(x, den_safe, w, label=f"Dense Fresh N=100 (16x3, ~{np.mean([r['denseCfPerQ'] for r in rows]):.1f} cf/q)", color=C_LATFIRST, edgecolor="#475569", linewidth=0.55)
    b3 = ax1.bar(x + w, zs_safe, w, label="Zero-Shot Transfer (N=0, 220 schemas)", color=C_LIN, edgecolor="#475569", linewidth=0.55)

    # Highlight largest Dense vs Sparse improvement dynamically
    best_i = int(np.argmax([r["deltaDenseVsSparse800Safe"] for r in rows]))
    best_pp = rows[best_i]["deltaDenseVsSparse800Safe"] * 100.0
    ax1.annotate(
        f"{best_pp:+.1f} pp vs Sparse",
        xy=(best_i, den_safe[best_i]),
        xytext=(best_i, min(1.13, den_safe[best_i] + 0.12)),
        ha="center",
        fontsize=7.4,
        fontweight="semibold",
        color="#c2410c",
        arrowprops=dict(arrowstyle="->", color="#ea580c", lw=1.1),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8.0)
    ax1.set_ylim(0.55, 1.19)
    ax1.axhline(0.90, color="#94a3b8", linestyle=":", linewidth=0.9)
    ax1.set_ylabel("Normalized SafeGate Pareto HV (Oracle = 1.0)")
    ax1.set_title("(a) SafeGate HV Across All 8 Held-Out Splits")
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True)

    # Panel (b): Counterfactual Density + Diversity Ladder (Mean across 8 splits)
    regimes = [
        f"Sparse 1-Schema\n(4x1, {np.mean([r['sparseCfPerQ'] for r in rows]):.1f} cf/q)",
        f"Dense 1-Schema\n(16x3, {np.mean([r['denseCfPerQ'] for r in rows]):.1f} cf/q)",
        "Multi-Schema ZS\n(220 Sch, ~57 cf/q)",
    ]
    xr = np.arange(len(regimes))
    mean_raw = [
        np.mean([r["sparse800HvRaw"] for r in rows]),
        np.mean([r["denseHvRaw"] for r in rows]),
        np.mean([r["zeroShotHvRaw"] for r in rows]),
    ]
    mean_safe = [
        np.mean([r["sparse800HvSafe"] for r in rows]),
        np.mean([r["denseHvSafe"] for r in rows]),
        np.mean([r["zeroShotHvSafe"] for r in rows]),
    ]
    raw_delta_pp = (mean_raw[1] - mean_raw[0]) * 100.0
    ax2.bar(xr - 0.17, mean_raw, 0.32, label="Mean Raw HV (n=8)", color="#94a3b8", edgecolor="#475569", linewidth=0.55)
    ax2.bar(xr + 0.17, mean_safe, 0.32, label="Mean SafeGate HV (n=8)", color=C_IOCAPPED, edgecolor="#475569", linewidth=0.55)
    for i, (vr, vs) in enumerate(zip(mean_raw, mean_safe)):
        ax2.text(i - 0.17, vr + 0.008, f"{vr:.3f}", ha="center", fontsize=7.6, fontweight="semibold", color="#334155")
        ax2.text(i + 0.17, vs + 0.008, f"{vs:.3f}", ha="center", fontsize=7.6, fontweight="semibold", color="#047857")
    ax2.set_xticks(xr)
    ax2.set_xticklabels(regimes, fontsize=8.0)
    ax2.set_ylim(min(min(mean_raw), min(mean_safe)) - 0.08, 0.99)
    ax2.set_ylabel("Mean Pareto Hypervolume (8 Splits)")
    ax2.set_title(f"(b) Density vs. Diversity ({raw_delta_pp:+.1f} pp Raw Dense Gain)")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig13_dense_counterfactual_ablation")


def plot_fig14_sfmp_symmetry_ablation(p3d: dict, p4: dict, p5: dict) -> None:
    """2-panel unbiased synthesis: (a) 8-split HV Ladder showing SFMP + Non-Greedy + ML + Adapter; (b) Symmetric +SFMP vs No-SFMP J/J_O across lambda."""
    zs_rows = [r for r in p5["fineTuneSweep"] if r["kind"] == "zeroshot"]
    ft_rows = [r for r in p5["fineTuneSweep"] if r["kind"] == "finetune" and r["budget"] == 200]
    ad_rows = [r for r in p5.get("adapterSweep", []) if r["kind"] == "adapter" and r["budget"] == 500]
    fr_rows = [r for r in p4["trainingBudgetSweep"] if r["budget"] == 800]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Mean Normalized Hypervolume across 8 held-out Study splits
    methods = [
        ("Greedy\n(No-SF)", np.mean([r.get("hvGreedyNoSfNorm", 0.0) for r in zs_rows]), "#94a3b8"),
        ("Greedy\n(+SF)", np.mean([r.get("hvGreedyNorm", 0.0) for r in zs_rows]), C_GREEDY),
        ("Anal-Lin\n(+SF)", np.mean([r.get("hvAnalNorm", 0.0) for r in zs_rows]), C_LIN),
        ("Fresh N=800\n(+SF)", np.mean([r["hvNorm"] for r in fr_rows]), C_SIM),
        ("Adapter N=500\n(+SF)", np.mean([r["hvNorm"] for r in ad_rows]) if ad_rows else 0.0, C_HEFT),
        ("FineTune N=200\n(+SF)", np.mean([r["hvNorm"] for r in ft_rows]), C_NONLIN),
        ("ZeroShot N=0\n(+SF)", np.mean([r["hvNorm"] for r in zs_rows]), C_LEARNED),
    ]
    xm = np.arange(len(methods))
    vals = [m[1] for m in methods]
    cols = [m[2] for m in methods]
    bars = ax1.bar(xm, vals, width=0.58, color=cols, edgecolor="#1e293b", linewidth=0.6)
    ax1.axhline(1.0, color=C_ORACLE, linestyle=":", linewidth=1.1, label="Empirical Oracle (1.0)")
    ax1.set_xticks(xm)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.0)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Mean Pareto HV (8 Held-Out Splits)")
    ax1.set_title("(a) Attribution Ladder: SFMP Parity, Non-Greedy & Transfer")
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel (b): Symmetric Regime Cost Ratio J / J_Oracle across lambda (With-SFMP vs No-SFMP)
    agg = p3d["aggLambdaSummary"]
    no_sf = p3d.get("aggNoSfmpSummary", [])
    xl = np.arange(len(agg))
    lams = [r["lambda"] for r in agg]
    ax2.plot(xl, [r["greedyTotalJ"] / r["oracleTotalJ"] for r in agg], marker="s", color=C_GREEDY, linewidth=1.8, label="Greedy (+SFMP)")
    ax2.plot(xl, [r["analLinTotalJ"] / r["oracleTotalJ"] for r in agg], marker="D", color=C_LIN, linewidth=1.9, label="Anal-Lin (+SFMP)")
    ax2.plot(xl, [r["zeroShotTotalJ"] / r["oracleTotalJ"] for r in agg], marker="o", color=C_LEARNED, linewidth=2.2, label="ZeroShot (+SFMP)")
    if no_sf:
        ax2.plot(xl, [r["greedyNoSfTotalJ"] / r["oracleTotalJ"] for r in no_sf], marker="s", linestyle="--", color="#94a3b8", linewidth=1.6, label="Greedy (No-SFMP)")
        ax2.plot(xl, [r["analNoSfTotalJ"] / r["oracleTotalJ"] for r in no_sf], marker="D", linestyle=":", color="#60a5fa", linewidth=1.6, label="Anal-Lin (No-SFMP)")
        ax2.plot(xl, [r["zeroShotNoSfTotalJ"] / r["oracleTotalJ"] for r in no_sf], marker="o", linestyle="--", color="#fb7185", linewidth=1.7, label="ZeroShot (No-SFMP)")
    ax2.axhline(1.0, color=C_ORACLE, linestyle=":", linewidth=1.1)
    ax2.set_xticks(xl)
    ax2.set_xticklabels([f"{l:.0e}".replace("e-0", "e-") for l in lams], rotation=25, fontsize=8.0)
    ax2.set_xlabel(r"I/O Penalty Weight $\lambda$ (ms/byte)")
    ax2.set_ylabel(r"Weighted Cost Ratio $J_\lambda / J_\lambda^{\mathrm{Oracle}}$")
    ax2.set_title(r"(b) Symmetric SFMP vs. No-SFMP $\lambda$-Sweep (Phase 3D)")
    ax2.set_ylim(0.95, 2.25)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.0, frameon=True)

    fig.tight_layout(w_pad=1.8)
    save_fig(fig, "fig14_sfmp_symmetry_ablation")


def main() -> None:
    p0 = json.loads((RESULTS_DIR / "phase0_gatekeeper.json").read_text(encoding="utf-8"))
    p1 = json.loads((RESULTS_DIR / "phase1_diagnostics.json").read_text(encoding="utf-8"))
    p2 = json.loads((RESULTS_DIR / "phase2_results.json").read_text(encoding="utf-8"))
    p3 = json.loads((RESULTS_DIR / "phase3_results.json").read_text(encoding="utf-8"))

    plot_fig1_gatekeeper(p0)
    plot_fig2_h1_h4(p1)
    plot_fig3_mechanisms(p2)
    plot_fig4_zeroshot_cross_schema(p3)
    plot_fig5_shifts_and_uncertainty(p2, p3)

    p3d_path = RESULTS_DIR / "phase3d_results.json"
    dom_path = RESULTS_DIR / "dom_calibration.json"
    if p3d_path.exists() and dom_path.exists():
        p3d = json.loads(p3d_path.read_text(encoding="utf-8"))
        plot_fig6_lambda_and_dom_cal(
            p3d,
            json.loads(dom_path.read_text(encoding="utf-8")),
        )
        if p3d.get("perSchemaResults") and "oracleDenseCurve" in p3d["perSchemaResults"][0]:
            plot_fig7_pareto_fronts(p3d)
            plot_fig8_greedy_window_and_safegate(p3d)

    p4_path = RESULTS_DIR / "phase4_indist_results.json"
    p5_path = RESULTS_DIR / "phase5_transfer_results.json"
    p5_dense_path = RESULTS_DIR / "phase5_dense_ablation.json"
    lc_path = RESULTS_DIR / "phase2_lifecycle_results.json"
    if p4_path.exists() and p5_path.exists():
        p4 = json.loads(p4_path.read_text(encoding="utf-8"))
        p5 = json.loads(p5_path.read_text(encoding="utf-8"))
        plot_fig9_training_budget_sweep(p4, p5)
        plot_fig11_transfer_gap_closure(p4, p5)
        plot_fig12_transfer_gap_decomposition(p5)
        if p3d_path.exists():
            plot_fig14_sfmp_symmetry_ablation(json.loads(p3d_path.read_text(encoding="utf-8")), p4, p5)
    if p5_dense_path.exists():
        plot_fig13_dense_ablation(json.loads(p5_dense_path.read_text(encoding="utf-8")))
    if lc_path.exists():
        plot_fig10_deployment_lifecycle(json.loads(lc_path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
