#!/usr/bin/env python3
"""
Generate theoretical performance analysis figures for the SpanQL paper.
Replaces the earlier fabricated-data chart with analytically derived curves.
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ---------------------------------------------------------------------------
# Publication styling
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "legend.frameon": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.15,
    "grid.linestyle": "-",
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
})

COLOR_SEQ    = "#7F8C8D"   # neutral grey
COLOR_NAIVE  = "#3498DB"   # blue
COLOR_SPANQL = "#E76F51"   # burnt coral (our method)

# ===========================================================================
# Figure 1 — Theoretical Latency Scaling Laws
# ===========================================================================
#
# Model assumptions (stated in the paper):
#   Sequential  : T_seq(d)      = d * T_r
#   Naive Par.  : T_naive(d)    = d * T_r / b   (b = avg branching factor ~1.67)
#   SpanQL CBO  : T_cbo(d,p)   = (1-p)*d*T_r/b  (p = pruning fraction = 0.40)
#
# Units: normalized by T_r (single resolver time).
# ---------------------------------------------------------------------------
b = 1.67          # average branching factor used in running example
p = 0.40          # pruning fraction

depths = np.linspace(1, 6, 300)
d_ticks = np.arange(1, 7)

y_seq   = depths
y_naive = depths / b
y_cbo   = (1 - p) * depths / b

fig, ax = plt.subplots(figsize=(4.5, 3.0))

ax.plot(depths, y_seq,   label="Sequential",          color=COLOR_SEQ,    linestyle="--",  linewidth=1.8)
ax.plot(depths, y_naive, label="Naive Parallel",       color=COLOR_NAIVE,  linestyle="-.",  linewidth=1.8)
ax.plot(depths, y_cbo,   label=r"SpanQL CBO ($p{=}0.40$)", color=COLOR_SPANQL, linestyle="-", linewidth=2.0)

# Shade the CBO gain over Naive Parallel
ax.fill_between(depths, y_cbo, y_naive, alpha=0.13, color=COLOR_SPANQL, label="CBO gain")

# Annotate speedup at depth 6
speedup = y_naive[-1] / y_cbo[-1]
ax.annotate(
    f"{speedup:.1f}$\\times$ speedup",
    xy=(6, y_cbo[-1]),
    xytext=(4.2, 2.6),
    arrowprops=dict(facecolor="#2C3E50", arrowstyle="->",
                    connectionstyle="arc3,rad=0.25", lw=1.2),
    fontsize=8.5, fontweight="bold", color="#2C3E50"
)

ax.set_xlabel("Query Graph Depth $d$")
ax.set_ylabel(r"Normalized Latency ($T \,/\, T_r$)")
ax.set_xticks(d_ticks)
ax.set_xlim(0.8, 6.2)
ax.set_ylim(0, 4.0)
ax.legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig("fig_latency_scaling.pdf")
plt.savefig("fig_latency_scaling.png", dpi=300)
print("Saved fig_latency_scaling.pdf / .png")
plt.close()


# ===========================================================================
# Figure 2 — Wire Payload Size Comparison
# ===========================================================================
#
# Model (stated in the paper):
#   GraphQL POST : B_gql(F)  = 30 + 11*F     bytes  (avg field name 8 chars)
#   REST GET     : B_rest(F) = 45 +  9*F     bytes  (URL + params per field)
#   SpanQL GET   : B_sp(F)   = 35 + 12*Fp    bytes  Fp = 0.30*F
#                  bitmask q fixed at ceil(M/6) ≈ 9 bytes for M=50 slot schema
#
# Units: payload bytes (query encoding only, excluding HTTP headers).
# ---------------------------------------------------------------------------
M = 50                    # total schema slots (2-entity schema, depth 4)
q_bytes = int(np.ceil(M / 6))   # 9 bytes — fixed regardless of F
filter_frac = 0.30        # 30% of selections carry filter values
avg_filter_bytes = 12     # bytes per filter key-value pair in p param
url_overhead = 25 + q_bytes  # r=N&q=...&p= overhead

fields = np.arange(1, 31)

B_gql  = 30 + 11 * fields
B_rest = 45 +  9 * fields
B_sp   = url_overhead + filter_frac * fields * avg_filter_bytes

fig, ax = plt.subplots(figsize=(4.5, 3.0))

ax.plot(fields, B_gql,  label="GraphQL POST",   color=COLOR_NAIVE,  linestyle="-.", linewidth=1.8)
ax.plot(fields, B_rest, label="REST GET",        color=COLOR_SEQ,    linestyle="--", linewidth=1.8)
ax.plot(fields, B_sp,   label="SpanQL GNS GET", color=COLOR_SPANQL, linestyle="-",  linewidth=2.0)

# Annotate compression ratio at F=30
ratio = B_gql[-1] / B_sp[-1]
ax.annotate(
    f"{ratio:.1f}$\\times$ smaller",
    xy=(30, B_sp[-1]),
    xytext=(18, 230),
    arrowprops=dict(facecolor="#2C3E50", arrowstyle="->",
                    connectionstyle="arc3,rad=-0.25", lw=1.2),
    fontsize=8.5, fontweight="bold", color="#2C3E50"
)

ax.set_xlabel("Selected Fields $F$")
ax.set_ylabel("Query Payload Size (bytes)")
ax.set_xlim(1, 30)
ax.set_ylim(0, 375)
ax.yaxis.set_major_locator(ticker.MultipleLocator(50))
ax.legend(loc="upper left", fontsize=8)

plt.tight_layout()
plt.savefig("fig_wire_comparison.pdf")
plt.savefig("fig_wire_comparison.png", dpi=300)
print("Saved fig_wire_comparison.pdf / .png")
plt.close()

print("\nAll figures generated successfully.")
