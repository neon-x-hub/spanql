#!/usr/bin/env python3
"""
Generate publication-quality empirical benchmark figures from
benchmarks/results/summary.csv, styled to match paper/gen_perf_charts.py.

Outputs PDF (vector) and PNG (300 DPI) files into benchmarks/plots/.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Publication styling (aligned with paper/gen_perf_charts.py)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.16,
    "grid.linestyle": "-",
    "lines.linewidth": 1.9,
    "lines.markersize": 5.5,
})

# Colorblind-safe palette consistent with paper/gen_perf_charts.py
C_VANILLA   = "#7F8C8D"  # neutral grey
C_DL        = "#3498DB"  # blue
C_HH_STATS  = "#E76F51"  # burnt coral (SpanQL full CBO)
C_HH_NOSTAT = "#F4A261"  # sandy orange
C_HL_STATS  = "#2A9D8F"  # teal
C_LH_STATS  = "#264653"  # deep teal
C_LL_STATS  = "#9B59B6"  # muted purple (unlinked worst-case)

PLOTS_DIR = Path(__file__).resolve().parent
CSV_PATH = PLOTS_DIR.parent / "results" / "summary.csv"

df = pd.read_csv(CSV_PATH)


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = PLOTS_DIR / f"{stem}.pdf"
    png_path = PLOTS_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_path.name} / {png_path.name}")


# ===========================================================================
# Figure 1: Latency Scaling Across Dataset Sizes (0ms & 2ms DB RTT)
# ===========================================================================
def plot_latency_scaling() -> None:
    sizes = ["small", "medium", "large"]
    size_labels = ["Small\n(3.8k rows)", "Medium\n(28.7k rows)", "Large\n(85.9k rows)"]
    x = np.arange(len(sizes))

    series_0ms = [
        ("graphql_vanilla",                    "GraphQL (Vanilla)",             C_VANILLA,   "--",  "o"),
        ("graphql_dataloader",                 "GraphQL + DataLoader",          C_DL,        "-.",  "s"),
        ("spanql:heavy_res_heavy_prune:stats", "SpanQL (Heavy Res + Prune)",    C_HH_STATS,  "-",   "D"),
        ("spanql:heavy_res_light_prune:stats", "SpanQL (Heavy Res, Light Prune)", C_HL_STATS, "-",   "^"),
        ("spanql:light_res_light_prune:stats", "SpanQL (Light Res + Prune)",    C_LL_STATS,  ":",   "v"),
    ]

    series_2ms = [
        ("graphql_dataloader",                 "GraphQL + DataLoader",          C_DL,        "-.",  "s"),
        ("spanql:heavy_res_heavy_prune:stats", "SpanQL (Heavy Res + Prune)",    C_HH_STATS,  "-",   "D"),
        ("spanql:heavy_res_light_prune:stats", "SpanQL (Heavy Res, Light Prune)", C_HL_STATS, "-",   "^"),
        ("spanql:light_res_heavy_prune:stats", "SpanQL (Light Res, Heavy Prune)", C_LH_STATS, "-",   "P"),
        ("spanql:light_res_light_prune:stats", "SpanQL (Light Res + Prune)",    C_LL_STATS,  ":",   "v"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=False)

    # Panel (a): 0ms in-process SQLite
    for sys_name, label, color, ls, marker in series_0ms:
        vals = [
            df[(df["datasetSize"] == s) & (df["dbRttMs"] == 0) & (df["system"] == sys_name)]["meanTotalMs"].sum()
            for s in sizes
        ]
        ax1.plot(x, vals, label=label, color=color, linestyle=ls, marker=marker, zorder=3)

    # Annotate speedup on large (0ms)
    gql_v_lg = df[(df["datasetSize"] == "large") & (df["dbRttMs"] == 0) & (df["system"] == "graphql_vanilla")]["meanTotalMs"].sum()
    gql_d_lg = df[(df["datasetSize"] == "large") & (df["dbRttMs"] == 0) & (df["system"] == "graphql_dataloader")]["meanTotalMs"].sum()
    spq_lg   = df[(df["datasetSize"] == "large") & (df["dbRttMs"] == 0) & (df["system"] == "spanql:heavy_res_heavy_prune:stats")]["meanTotalMs"].sum()
    ax1.annotate(
        f"{gql_v_lg/spq_lg:.2f}$\\times$ vs Vanilla\n{gql_d_lg/spq_lg:.2f}$\\times$ vs DataLoader",
        xy=(2, spq_lg),
        xytext=(0.72, 1220),
        arrowprops=dict(facecolor="#2C3E50", arrowstyle="->", connectionstyle="arc3,rad=0.2", lw=1.0),
        fontsize=7.5, fontweight="bold", color="#2C3E50",
    )

    ax1.set_title("(a) In-Process SQLite (0 ms RTT)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(size_labels)
    ax1.set_ylabel("10-Query Workload Mean Latency (ms)")
    ax1.set_ylim(0, 1950)

    # Panel (b): 2ms simulated DB RTT
    for sys_name, label, color, ls, marker in series_2ms:
        vals = [
            df[(df["datasetSize"] == s) & (df["dbRttMs"] == 2) & (df["system"] == sys_name)]["meanTotalMs"].sum()
            for s in sizes
        ]
        ax2.plot(x, vals, label=label, color=color, linestyle=ls, marker=marker, zorder=3)

    dl_2_lg = df[(df["datasetSize"] == "large") & (df["dbRttMs"] == 2) & (df["system"] == "graphql_dataloader")]["meanTotalMs"].sum()
    lh_2_lg = df[(df["datasetSize"] == "large") & (df["dbRttMs"] == 2) & (df["system"] == "spanql:light_res_heavy_prune:stats")]["meanTotalMs"].sum()
    ax2.annotate(
        f"Less greedy serialization\n(Light Res, Heavy Prune: {lh_2_lg:.0f} ms)",
        xy=(2, lh_2_lg),
        xytext=(0.15, 1340),
        arrowprops=dict(facecolor="#264653", arrowstyle="->", connectionstyle="arc3,rad=-0.18", lw=1.0),
        fontsize=7.5, fontweight="bold", color="#264653",
    )

    ax2.set_title("(b) Networked DB Simulation (2 ms RTT)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(size_labels)
    ax2.set_ylim(0, 1800)

    # Shared legend above both panels
    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    by_label = dict(zip(labels1 + labels2, handles1 + handles2))
    fig.legend(
        by_label.values(),
        by_label.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3,
        columnspacing=1.2,
        handlelength=2.0,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.90])
    save_fig(fig, "fig_bench_scaling")


# ===========================================================================
# Figure 2: DB I/O Bytes & Latency-I/O Pareto Tradeoff (Large Dataset)
# ===========================================================================
def plot_dbio_and_pareto() -> None:
    sub = df[(df["datasetSize"] == "large") & (df["dbRttMs"] == 0)]
    agg = sub.groupby("system", as_index=False).agg({
        "meanTotalMs": "sum",
        "dbBytesRead": "sum",
        "sqlQueries": "sum",
        "rowsReturned": "sum",
    })
    agg["dbMB"] = agg["dbBytesRead"] / (1024 * 1024)

    order = [
        ("graphql_vanilla",                    "GraphQL Vanilla",          C_VANILLA),
        ("graphql_dataloader",                 "GraphQL + DataLoader",     C_DL),
        ("spanql:heavy_res_heavy_prune:stats", "SpanQL HeavyRes+Prune (S)",C_HH_STATS),
        ("spanql:heavy_res_heavy_prune:nostats","SpanQL HeavyRes+Prune (NS)",C_HH_NOSTAT),
        ("spanql:heavy_res_light_prune:stats", "SpanQL HeavyRes+LtPrune (S)",C_HL_STATS),
        ("spanql:light_res_heavy_prune:stats", "SpanQL LtRes+HeavyPrune (S)",C_LH_STATS),
        ("spanql:light_res_light_prune:stats", "SpanQL LtRes+LtPrune (S)", C_LL_STATS),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"wspace": 0.34})

    # Panel (a): Horizontal bar chart of DB I/O (MB) with SQL query annotations
    y = np.arange(len(order))
    mb_vals, sql_vals, labels, colors = [], [], [], []
    for sys_key, lbl, col in order:
        row = agg[agg["system"] == sys_key].iloc[0]
        mb_vals.append(row["dbMB"])
        sql_vals.append(int(row["sqlQueries"]))
        labels.append(lbl)
        colors.append(col)

    bars = ax1.barh(y, mb_vals, color=colors, height=0.62, edgecolor="white", linewidth=0.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("Total DB Bytes Read (MB)")
    ax1.set_title("(a) DB I/O & SQL Queries (Large)")
    ax1.set_xlim(0, 44)

    for bar, mb, sq in zip(bars, mb_vals, sql_vals):
        ax1.text(
            bar.get_width() + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{mb:.1f} MB ({sq:,} SQL)",
            va="center",
            fontsize=7.2,
            color="#2C3E50",
        )

    # Panel (b): Latency vs DB I/O Pareto scatter (Large, 0ms)
    for sys_key, lbl, col in order:
        row = agg[agg["system"] == sys_key].iloc[0]
        marker = "D" if "heavy_res_heavy_prune:stats" in sys_key else "o"
        size = 65 if "heavy_res_heavy_prune:stats" in sys_key else 50
        ax2.scatter(row["dbMB"], row["meanTotalMs"], color=col, s=size, marker=marker, zorder=4, edgecolors="white", linewidth=0.7)

    # Clean non-overlapping annotations on Pareto plot
    ann_offsets = {
        "graphql_vanilla":                     (5.5, 1060),
        "graphql_dataloader":                  (7.2, 560),
        "spanql:heavy_res_heavy_prune:stats":  (12.2, 235),
        "spanql:heavy_res_light_prune:stats":  (9.2, 395),
        "spanql:light_res_light_prune:stats":  (18.5, 1580),
    }
    short_names = {
        "graphql_vanilla": "Vanilla GQL",
        "graphql_dataloader": "DataLoader",
        "spanql:heavy_res_heavy_prune:stats": "SpanQL Heavy (Stats)",
        "spanql:heavy_res_light_prune:stats": "SpanQL Light Prune",
        "spanql:light_res_light_prune:stats": "SpanQL Unlinked",
    }
    for sys_key, (tx, ty) in ann_offsets.items():
        row = agg[agg["system"] == sys_key].iloc[0]
        ax2.annotate(
            short_names[sys_key],
            xy=(row["dbMB"], row["meanTotalMs"]),
            xytext=(tx, ty),
            arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.7),
            fontsize=7.3,
            color="#2C3E50",
        )

    # Highlight non-greedy target zone (lower latency + lower DB I/O)
    rect = plt.Rectangle((0.6, 55), 3.3, 210, facecolor="#2A9D8F", alpha=0.12, edgecolor="#2A9D8F", linestyle="--", lw=1.0)
    ax2.add_patch(rect)
    ax2.annotate(
        "Non-Greedy\nTarget Zone",
        xy=(2.8, 130),
        xytext=(14.5, 45),
        arrowprops=dict(arrowstyle="->", color="#1B6B61", lw=0.9, connectionstyle="arc3,rad=-0.12"),
        fontsize=7.3,
        color="#1B6B61",
        fontweight="bold",
    )

    ax2.set_xlabel("Total DB Bytes Read (MB)")
    ax2.set_ylabel("Mean Workload Latency (ms)")
    ax2.set_title("(b) Latency vs. DB I/O (Large)")
    ax2.set_xlim(0, 31)
    ax2.set_ylim(0, 1900)

    plt.tight_layout()
    save_fig(fig, "fig_bench_dbio_pareto")


# ===========================================================================
# Figure 3: Per-Query Speedup & DB I/O Ratio vs. DataLoader (Large, 0ms)
#           Directly motivates non-greedy / cost-aware pruning!
# ===========================================================================
def plot_per_query_comparison() -> None:
    sub = df[(df["datasetSize"] == "large") & (df["dbRttMs"] == 0)]

    q_order = [
        ("Q1_pub_deep_4",              "Q1\nDeep-4"),
        ("Q2_author_branch_3",         "Q2\nBranch-3"),
        ("Q3_author_rare_book",        "Q3\nRareBook"),
        ("Q4_pub_selective_author",    "Q4\nSelAuth"),
        ("Q5_book_rare_fanout",        "Q5\nFanout"),
        ("Q6_reader_vip_deep_4",       "Q6\nRev-4"),
        ("Q7_author_unprunable_title", "Q7\nInvTitle"),
        ("Q8_book_sales_mod_reviews",  "Q8\nHistLim"),
        ("Q9_pub_wide_projection",     "Q9\nWideProj"),
        ("Q10_book_mixed_branches",    "Q10\nDiamond"),
    ]

    speedups, io_ratios, labels = [], [], []
    for qid, lbl in q_order:
        dl_row = sub[(sub["queryId"] == qid) & (sub["system"] == "graphql_dataloader")].iloc[0]
        sp_row = sub[(sub["queryId"] == qid) & (sub["system"] == "spanql:heavy_res_heavy_prune:stats")].iloc[0]
        speedups.append(dl_row["meanTotalMs"] / max(1e-6, sp_row["meanTotalMs"]))
        io_ratios.append(sp_row["dbBytesRead"] / max(1, dl_row["dbBytesRead"]))
        labels.append(lbl)

    x = np.arange(len(q_order))
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.3), sharex=True)

    # Top panel: Latency Speedup over DataLoader (log scale)
    bar_colors_top = [C_HH_STATS if s >= 1.5 else C_HL_STATS for s in speedups]
    bars1 = ax1.bar(x, speedups, width=0.58, color=bar_colors_top, edgecolor="white", linewidth=0.6)
    ax1.axhline(1.0, color="#2C3E50", linestyle="--", linewidth=1.0, label="DataLoader baseline (1.0$\\times$)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 130)
    ax1.set_ylabel("Speedup vs. DataLoader")
    ax1.set_title("Per-Query Latency Speedup & DB I/O Ratio: SpanQL (Heavy Res+Prune, Stats) vs. DataLoader (Large)")
    ax1.legend(loc="upper right")

    for bar, s in zip(bars1, speedups):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            s * 1.12,
            f"{s:.1f}$\\times$",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if s >= 5 else "normal",
            color="#2C3E50",
        )

    # Bottom panel: DB I/O Ratio (SpanQL / DataLoader)
    bar_colors_bot = ["#C0392B" if r > 1.25 else "#2A9D8F" for r in io_ratios]
    bars2 = ax2.bar(x, io_ratios, width=0.58, color=bar_colors_bot, edgecolor="white", linewidth=0.6)
    ax2.axhline(1.0, color="#2C3E50", linestyle="--", linewidth=1.0)
    ax2.set_yscale("log")
    ax2.set_ylim(0.001, 28.0)
    ax2.set_ylabel("DB I/O Ratio (SpanQL / DL)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8)

    for bar, r in zip(bars2, io_ratios):
        label_txt = f"{r:.2f}$\\times$" if r >= 0.05 else f"{r:.3f}$\\times$"
        if 0.4 <= r < 1.0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                r * 0.55,
                label_txt,
                ha="center",
                va="center",
                fontsize=7.1,
                fontweight="bold",
                color="white",
            )
        else:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                r * 1.22,
                label_txt,
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold" if r > 1.25 else "normal",
                color="#8E241B" if r > 1.25 else "#1B6B61",
            )

    ax2.annotate(
        "1:N greedy JOIN pruning overfetches (>1$\\times$ DB I/O)",
        xy=(4.68, 3.6),
        xytext=(2.05, 13.5),
        ha="center",
        fontsize=7.5,
        color="#8E241B",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.8, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FDEDEC", edgecolor="#C0392B", lw=0.7),
    )

    plt.tight_layout()
    save_fig(fig, "fig_bench_per_query")


# ===========================================================================
# Figure 4: Planning Overhead Breakdown & Request Wire Efficiency
# ===========================================================================
def plot_overhead_and_wire() -> None:
    sizes = ["small", "medium", "large"]
    size_labels = ["Small", "Medium", "Large"]
    x = np.arange(len(sizes))

    sp_sub = df[(df["dbRttMs"] == 0) & (df["system"] == "spanql:heavy_res_heavy_prune:stats")]
    plan_ms = [sp_sub[sp_sub["datasetSize"] == s]["meanPlanningMs"].sum() for s in sizes]
    exec_ms = [sp_sub[sp_sub["datasetSize"] == s]["meanExecutionMs"].sum() for s in sizes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))

    # Panel (a): Stacked bar of Planning+Stitch vs Execution
    ax1.bar(x, exec_ms, width=0.5, label="DB Execution", color=C_DL, edgecolor="white")
    ax1.bar(x, plan_ms, width=0.5, bottom=exec_ms, label="Plan + Decode + Stitch", color=C_HH_STATS, edgecolor="white")
    ax1.set_xticks(x)
    ax1.set_xticklabels(size_labels)
    ax1.set_ylabel("Mean 10-Query Time (ms)")
    ax1.set_title("(a) SpanQL Overhead vs. Execution")
    ax1.set_ylim(0, 310)
    ax1.legend(loc="upper left")

    for xi, pm, em in zip(x, plan_ms, exec_ms):
        pct = 100.0 * pm / max(1e-6, pm + em)
        ax1.text(xi, pm + em + 6, f"{pm:.1f} ms\n({pct:.1f}%)", ha="center", va="bottom", fontsize=7.5, color="#2C3E50")

    # Panel (b): Per-Query Wire Request Size (Bytes)
    large_0 = df[(df["datasetSize"] == "large") & (df["dbRttMs"] == 0)]
    q_ids = [
        "Q1_pub_deep_4", "Q2_author_branch_3", "Q3_author_rare_book", "Q4_pub_selective_author",
        "Q5_book_rare_fanout", "Q6_reader_vip_deep_4", "Q7_author_unprunable_title",
        "Q8_book_sales_mod_reviews", "Q9_pub_wide_projection", "Q10_book_mixed_branches",
    ]
    q_short = [f"Q{i}" for i in range(1, 11)]
    gql_wire = [large_0[(large_0["queryId"] == q) & (large_0["system"] == "graphql_dataloader")].iloc[0]["wireRequestBytes"] for q in q_ids]
    sp_wire  = [large_0[(large_0["queryId"] == q) & (large_0["system"] == "spanql:heavy_res_heavy_prune:stats")].iloc[0]["wireRequestBytes"] for q in q_ids]

    qx = np.arange(len(q_ids))
    w = 0.36
    ax2.bar(qx - w / 2, gql_wire, width=w, label="GraphQL POST", color=C_DL, edgecolor="white")
    ax2.bar(qx + w / 2, sp_wire, width=w, label="SpanQL GET", color=C_HH_STATS, edgecolor="white")
    ax2.set_xticks(qx)
    ax2.set_xticklabels(q_short, fontsize=8)
    ax2.set_ylabel("Request Wire Size (bytes)")
    ax2.set_title("(b) Empirical Wire Payload per Query")
    ax2.set_ylim(0, 470)
    ax2.legend(loc="upper left")

    avg_ratio = np.mean(gql_wire) / np.mean(sp_wire)
    ax2.text(
        9.45, 455,
        f"Avg: {np.mean(sp_wire):.0f} B vs {np.mean(gql_wire):.0f} B\n({avg_ratio:.1f}$\\times$ smaller)",
        ha="right", va="top", fontsize=7.3, fontweight="bold", color="#2C3E50",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F0", edgecolor=C_HH_STATS, lw=0.7),
    )

    plt.tight_layout()
    save_fig(fig, "fig_bench_overhead_wire")


if __name__ == "__main__":
    plot_latency_scaling()
    plot_dbio_and_pareto()
    plot_per_query_comparison()
    plot_overhead_and_wire()
    print("All benchmark figures generated successfully.")
