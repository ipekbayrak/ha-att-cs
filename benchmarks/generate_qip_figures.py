#!/usr/bin/env python3
"""
Generate all 5 publication figures for the Springer Quantum Information Processing (QIP)
single-column manuscript (sn-jnl textwidth = 372 pt = 5.15 in).

Publication visual redesign (v0.3.4):
  - Fig 1: (a) H2O 12q L1 coefficient-weight distribution; (b) clean frameless editorial
           quantum circuits contrasting entangled cluster state vs. product bitstring |1100>.
  - Fig 2: (a) Generously spaced 2-group 5-class Hadamard-free move cards with true circular
           CNOT targets and explicit 'Weight-1 pair' labels; (b) REAL Pass 1 vs. Pass 2
           optimization trajectory on 12q CO2 (from archived JSON); (c) sleek heavy-hex pool.
  - Fig 3: (a) Coefficient-weighted Pauli length (11 active spaces); (b) taller, un-squashed
           5-seed heavy-hex Sequential depth bars; (c) ABSOLUTE 8-16q GM heavy-hex depth
           across Sequential MST, external TKET PauliSimp, and in-package QWC Pauli-net.
  - Fig 4 (fig5_tapering_alpha_and_guide): (a) Exact Z2 tapering; (b) alpha_avg plateau;
           (c) 8-workload x 7-encoding annotated winner heatmap (100% programmatic from JSON).
  - Fig 5 (fig4_heron_qdrift_and_vqe): Symmetric 5-seed IBM Heron r2 qDRIFT & ADAPT-VQE
           with clean vertical headroom above error bars.
"""
import argparse
import json
import math
from collections import deque
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Circle, Rectangle
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" if (HERE / "data").exists() else HERE.parent / "ha_att_cs_pkg" / "benchmarks" / "data"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Okabe-Ito colorblind-safe palette
C_BK = "#D55E00"
C_HATT = "#E69F00"
C_JW = "#7F8C8D"
C_JWF = "#009E73"
C_HATTW = "#00B4D8"
C_RSD = "#2CA02C"
C_HFCS = "#0072B2"
C_BONS = "#7B3F9E"
C_YUSA5 = "#8E5EA2"
C_RED = "#C0392B"
C_SLATE = "#2C3E50"
C_TEAL = "#148F77"
C_SILVER = "#BFC9CA"

SHORT_MOL = {
    "OXA-MA+CO2_8q": "OXA\n8q",
    "LiH_10q": "LiH\n10q",
    "H2O_12q": "H₂O\n12q",
    "N2_12q": "N₂\n12q",
    "CO2_12q": "CO₂\n12q",
    "OXA-MA+CO2_12q": "OXA\n12q",
    "H2O_16q": "H₂O\n16q",
    "N2_20q": "N₂\n20q",
    "OXA-MA+CO2_20q": "OXA\n20q",
    "H2O_24q": "H₂O\n24q",
    "N2_24q": "N₂\n24q",
}


def _save(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def _draw_gate_box(ax, x, y, w, h, label, fc="#FFFFFF", ec="#222222", tc="#111111", fs=7.2, lw=0.95):
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        facecolor=fc, edgecolor=ec, lw=lw, zorder=4,
    )
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=5)


def _draw_cnot(ax, x, y_ctrl, y_targ, col="#0072B2", rx=0.22, ry=0.22, lw=1.25):
    ax.plot([x, x], [y_ctrl, y_targ], color=col, lw=lw, zorder=3)
    ax.scatter([x], [y_ctrl], s=22, color=col, zorder=5)
    c = Ellipse((x, y_targ), width=2 * rx, height=2 * ry, facecolor="white", edgecolor=col, lw=lw, zorder=4)
    ax.add_patch(c)
    ax.plot([x - rx * 0.65, x + rx * 0.65], [y_targ, y_targ], color=col, lw=lw * 0.85, zorder=5)
    ax.plot([x, x], [y_targ - ry * 0.65, y_targ + ry * 0.65], color=col, lw=lw * 0.85, zorder=5)


def _draw_cz(ax, x, y1, y2, col="#0072B2", lw=1.25):
    ax.plot([x, x], [y1, y2], color=col, lw=lw, zorder=3)
    ax.scatter([x, x], [y1, y2], s=22, color=col, zorder=5)


def make_fig1(comp: dict, out_dir: Path):
    """Fig 1 (6.2 x 3.20 in):
       (a) H2O 12q L1 coefficient-weight distribution
       (b) Clean editorial circuit + visual state-graph contrast (cluster state vs. product bitstring)
    """
    fig = plt.figure(figsize=(6.2, 3.20))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.12], wspace=0.14)

    # --- Panel (a) ---
    ax = fig.add_subplot(gs[0])
    hist = comp["h2o_12q_weight_histograms_pct"]
    methods = [
        ("Bravyi-Kitaev", "BK", C_BK),
        ("HATT (Official)", "HATT", C_HATT),
        ("Jordan-Wigner", "JW", C_JW),
        ("HATT-Weighted", "HATT-W", C_HATTW),
        ("HFCS (Default)", "HFCS", C_HFCS),
    ]
    cats = ["1–2 qubits\n(local)", "3–4 qubits\n(medium)", "5+ qubits\n(long)"]
    x = np.arange(len(cats))
    width = 0.165

    for idx, (mkey, mlbl, col) in enumerate(methods):
        h = hist[mkey]
        vals = [h["w1"] + h["w2"], h["w3_4"], h["w5_6"] + h["w7_plus"]]
        offset = (idx - 2.0) * width
        bars = ax.bar(
            x + offset, vals, width=width * 0.88, label=mlbl, color=col,
            edgecolor="white", linewidth=0.45, zorder=3,
        )
        for b, v in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=7.0, rotation=90,
                fontweight="bold" if mkey == "HFCS (Default)" else "normal",
                color=C_HFCS if mkey == "HFCS (Default)" else "#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylabel("Share of total $L_1$ weight (%)", fontsize=8.0)
    ax.set_ylim(0, 96)
    ax.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax.set_title("(a) H₂O (12q): $L_1$ coefficient-weight share", pad=6, fontsize=8.3)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=6.9, columnspacing=0.70, handlelength=1.10)

    tail_hfcs = hist["HFCS (Default)"]["w5_6"] + hist["HFCS (Default)"]["w7_plus"]
    ax.annotate(
        "6.8× less 5+q vs. BK\n(4.5× JW, 2.3× HATT)",
        xy=(2 + 2.0 * width, tail_hfcs + 14.5),
        xytext=(1.92, 66.5),
        ha="center", fontsize=6.6, fontweight="bold", color=C_HFCS,
        bbox=dict(boxstyle="round,pad=0.20", fc="#F2F8FC", ec=C_HFCS, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=C_HFCS, lw=1.05, connectionstyle="arc3,rad=-0.12"),
    )

    # --- Panel (b): Clean editorial schematic (zero chunky boxes) ---
    axb = fig.add_subplot(gs[1])
    axb.set_xlim(0, 11.45)
    axb.set_ylim(0, 10.0)
    axb.axis("off")
    axb.set_title("(b) Reference-state entanglement", pad=6, fontsize=8.3)

    # Subtle top tint + thin left accent bar (Unrestricted)
    axb.add_patch(Rectangle((0.05, 5.25), 11.35, 4.45, facecolor="#FDF7F5", edgecolor="none", zorder=0))
    axb.add_patch(Rectangle((0.05, 5.25), 0.16, 4.45, facecolor=C_BK, edgecolor="none", zorder=1))
    axb.text(0.42, 9.48, "Unrestricted Clifford search (allows H)", fontsize=7.5, fontweight="bold", color=C_BK, va="top")
    axb.text(0.42, 8.76, "Z→X mixing entangles reference (0–13 CZ in 8–24q suite)", fontsize=6.2, color="#444444", va="top")

    ys_top = [7.78, 7.06, 6.34, 5.62]
    for qi, y in enumerate(ys_top):
        axb.text(0.42, y, f"$q_{qi}: |0\\rangle$", ha="left", va="center", fontsize=6.7, color="#333333")
        axb.plot([1.84, 5.65], [y, y], color="#333333", lw=0.90, zorder=2)
        _draw_gate_box(axb, 2.38, y, 0.56, 0.48, "H", fc="#FFFFFF", ec=C_BK, tc=C_BK, fs=6.7, lw=0.95)
    _draw_cz(axb, 3.20, ys_top[0], ys_top[1], col=C_BK, lw=1.2)
    _draw_cz(axb, 3.84, ys_top[1], ys_top[2], col=C_BK, lw=1.2)
    _draw_cz(axb, 4.48, ys_top[2], ys_top[3], col=C_BK, lw=1.2)
    _draw_gate_box(axb, 5.14, ys_top[1], 0.56, 0.48, "S", fc="#FFFFFF", ec=C_BK, tc=C_BK, fs=6.7, lw=0.95)

    # Arrow -> 4-node entangled linear cluster graph glyph (exact match to 3 CZ gates: q0-q1-q2-q3)
    axb.annotate("", xy=(6.46, 6.70), xytext=(5.82, 6.70),
                 arrowprops=dict(arrowstyle="->", color="#666666", lw=1.05))
    g_pts = [(7.02, 7.62), (8.12, 7.62), (8.12, 6.26), (7.02, 6.26)]
    for (x1, y1), (x2, y2) in [(g_pts[0], g_pts[1]), (g_pts[1], g_pts[2]), (g_pts[2], g_pts[3])]:
        axb.plot([x1, x2], [y1, y2], color=C_BK, lw=1.45, alpha=0.90, zorder=2)
    for qi, (gx, gy) in enumerate(g_pts):
        axb.add_patch(Ellipse((gx, gy), width=0.58, height=0.60, facecolor="#FDEBD0", edgecolor=C_BK, lw=1.05, zorder=4))
        axb.text(gx, gy, f"$q_{qi}$", ha="center", va="center", fontsize=5.9, fontweight="bold", color=C_BK, zorder=5)
    axb.text(8.62, 6.94, "4-qubit\ncluster\n(3 CZ shown)", ha="left", va="center",
             fontsize=6.4, fontweight="bold", color=C_BK, linespacing=1.22)

    # Subtle hairline divider
    axb.plot([0.05, 11.40], [4.98, 4.98], color="#D5D8DC", lw=0.85)

    # Subtle bottom tint + thin left accent bar (5-class Hadamard-free)
    axb.add_patch(Rectangle((0.05, 0.25), 11.35, 4.45, facecolor="#F3F9FD", edgecolor="none", zorder=0))
    axb.add_patch(Rectangle((0.05, 0.25), 0.16, 4.45, facecolor=C_HFCS, edgecolor="none", zorder=1))
    axb.text(0.42, 4.48, "5-class Hadamard-free subgroup (Prop. 1)", fontsize=7.5, fontweight="bold", color=C_HFCS, va="top")
    axb.text(0.42, 3.76, "Only {CNOT, CZ, S-CNOT} moves; no H gates", fontsize=6.6, color="#333333", va="top")

    ys_bot = [2.78, 2.06, 1.34, 0.62]
    for qi, y in enumerate(ys_bot):
        axb.text(0.42, y, f"$q_{qi}: |0\\rangle$", ha="left", va="center", fontsize=6.7, color="#222222")
        axb.plot([1.84, 5.65], [y, y], color="#333333", lw=0.90, zorder=2)
        if qi < 2:
            _draw_gate_box(axb, 3.72, y, 0.56, 0.48, "X", fc="#FFFFFF", ec=C_HFCS, tc=C_HFCS, fs=6.7, lw=0.95)

    # Arrow -> 4 unlinked independent product-state bit nodes
    axb.annotate("", xy=(6.46, 1.70), xytext=(5.82, 1.70),
                 arrowprops=dict(arrowstyle="->", color="#666666", lw=1.05))
    b_pts = [(7.02, 2.62), (8.12, 2.62), (8.12, 1.26), (7.02, 1.26)]
    b_vals = ["1", "1", "0", "0"]
    for (bx, by), bv in zip(b_pts, b_vals):
        fc_n = "#D6EAF8" if bv == "1" else "#FFFFFF"
        axb.add_patch(Ellipse((bx, by), width=0.58, height=0.60, facecolor=fc_n, edgecolor=C_HFCS, lw=1.05, zorder=4))
        axb.text(bx, by, bv, ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_HFCS, zorder=5)
    axb.text(8.62, 1.94, "Product\n|1100⟩\n(0 CZ)", ha="left", va="center",
             fontsize=6.6, fontweight="bold", color=C_HFCS, linespacing=1.22)

    fig.subplots_adjust(left=0.095, right=0.992, top=0.90, bottom=0.14)
    _save(fig, out_dir, "fig1_weight_and_zero_cz")


def make_fig2(comp: dict, out_dir: Path):
    """Fig 2 (6.2 x 4.65 in):
       (a) Spacious 2-group 5-class Hadamard-free move cards with true circular CNOT symbols
       (b) REAL Pass 1 vs. Pass 2 convergence plot on 12q CO2 (replaces text boxes!)
       (c) Clean IBM heavy-hex lattice and 3-option layout pool
    """
    fig = plt.figure(figsize=(6.2, 4.65))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.82, 1.22], width_ratios=[1.04, 1.08], hspace=0.30, wspace=0.20)

    # --- Panel (a): True aspect-corrected circuit cards with generous spacing ---
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_xlim(0, 12.0)
    ax1.set_ylim(0, 3.45)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("(a) Complete 5-class Hadamard-free two-qubit move set (Proposition 1; 48 Cliffords)",
                  pad=10, fontsize=8.0)

    # Subtle top group brackets
    ax1.plot([0.12, 7.04], [3.00, 3.00], color=C_HFCS, lw=0.85)
    ax1.text(3.58, 3.12, "Real / phase-free (3 classes)", ha="center", va="bottom",
             fontsize=6.7, fontweight="bold", color=C_HFCS)
    ax1.plot([7.46, 11.88], [3.00, 3.00], color="#A86200", lw=0.85)
    ax1.text(9.67, 3.12, "Phase-shifted (2 classes)", ha="center", va="bottom",
             fontsize=6.7, fontweight="bold", color="#A86200")

    moves = [
        ("CNOT(a→b)", "Weight-1 pair: (Z, X)", "cnot_ab", C_HFCS, "#F7FBFE", 0.12),
        ("CNOT(b→a)", "Weight-1 pair: (X, Z)", "cnot_ba", C_HFCS, "#F7FBFE", 2.48),
        ("CZ(a, b)", "Weight-1 pair: (Z, Z)", "cz", C_HFCS, "#F7FBFE", 4.84),
        ("S-CNOT(a→b)", "Weight-1 pair: (Z, Y)", "scnot_ab", "#A86200", "#FFFCF5", 7.46),
        ("S-CNOT(b→a)", "Weight-1 pair: (Y, Z)", "scnot_ba", "#A86200", "#FFFCF5", 9.82),
    ]
    cw = 2.06
    for (mname, mtarget, kind, col, fc, x0) in moves:
        p = FancyBboxPatch(
            (x0, 0.08), cw, 2.74,
            boxstyle="round,pad=0.04,rounding_size=0.14",
            facecolor=fc, edgecolor="#CBD5E1", lw=0.80,
        )
        ax1.add_patch(p)
        cx = x0 + cw / 2.0
        ax1.text(cx, 2.66, mname, ha="center", va="top", fontsize=7.2, fontweight="bold", color=col)

        ya, yb = 1.84, 1.00
        ax1.text(x0 + 0.19, ya, "a", ha="center", va="center", fontsize=7.0, family="monospace", color="#333333")
        ax1.text(x0 + 0.19, yb, "b", ha="center", va="center", fontsize=7.0, family="monospace", color="#333333")
        ax1.plot([x0 + 0.36, x0 + cw - 0.16], [ya, ya], color="#333333", lw=0.92, zorder=2)
        ax1.plot([x0 + 0.36, x0 + cw - 0.16], [yb, yb], color="#333333", lw=0.92, zorder=2)

        if kind == "cnot_ab":
            _draw_cnot(ax1, cx + 0.08, ya, yb, col=col, rx=0.20, ry=0.20, lw=1.2)
        elif kind == "cnot_ba":
            _draw_cnot(ax1, cx + 0.08, yb, ya, col=col, rx=0.20, ry=0.20, lw=1.2)
        elif kind == "cz":
            _draw_cz(ax1, cx + 0.08, ya, yb, col=col, lw=1.2)
        elif kind == "scnot_ab":
            _draw_gate_box(ax1, x0 + 0.80, yb, 0.42, 0.42, "S", fc="#FFFFFF", ec=col, tc=col, fs=6.9, lw=1.0)
            _draw_cnot(ax1, x0 + 1.48, ya, yb, col=col, rx=0.20, ry=0.20, lw=1.2)
        elif kind == "scnot_ba":
            _draw_gate_box(ax1, x0 + 0.80, ya, 0.42, 0.42, "S", fc="#FFFFFF", ec=col, tc=col, fs=6.9, lw=1.0)
            _draw_cnot(ax1, x0 + 1.48, yb, ya, col=col, rx=0.20, ry=0.20, lw=1.2)

        ax1.text(cx, 0.34, mtarget, ha="center", va="center", fontsize=5.8, color="#333333")

    # --- Panel (b): REAL Pass 1 vs. Pass 2 convergence trace on 12q CO2 ---
    ax2 = fig.add_subplot(gs[1, 0])
    tr = comp["pass1_vs_pass2_traces"]["CO2_12q"]
    p1_bk = tr["pass1_traces"]["Bravyi-Kitaev"]
    p1_jw = tr["pass1_traces"]["Jordan-Wigner"]
    p1_jwf = tr["pass1_traces"]["JW-Fiedler"]
    p2_best = tr["pass2_restarts"][tr["pass2_best_restart"]]["trace"]

    ax2.plot(range(len(p1_bk)), p1_bk, "--", color=C_BK, lw=1.25, alpha=0.85, label="Pass 1: BK seed")
    ax2.plot(range(len(p1_jw)), p1_jw, "-.", color=C_JW, lw=1.25, alpha=0.90, label="Pass 1: JW seed")
    ax2.plot(range(len(p1_jwf)), p1_jwf, "-s", color=C_JWF, lw=1.35, ms=3.8, label="Pass 1: JW-Fiedler")
    ax2.axhline(tr["pass1_best_L"], color=C_JWF, linestyle=":", lw=0.95, alpha=0.85)
    ax2.plot(range(len(p2_best)), p2_best, "-o", color=C_HFCS, lw=1.85, ms=2.9, label="Pass 2: best RSD (r=1)", zorder=5)
    ax2.scatter([len(p2_best) - 1], [p2_best[-1]], marker="*", s=95, color="#F39C12", edgecolor=C_HFCS, lw=0.8, zorder=7)

    ax2.annotate(
        f"Pass 1 plateau ({tr['pass1_best_L']:.3f})",
        xy=(1.1, tr["pass1_best_L"] + 0.015), xytext=(0.35, 4.56),
        fontsize=6.0, fontweight="bold", color=C_JWF,
        arrowprops=dict(arrowstyle="->", color=C_JWF, lw=0.85),
    )
    ax2.annotate(
        f"Pass 2 escape\n({p2_best[-1]:.3f}, 0 CZ)",
        xy=(len(p2_best) - 1, p2_best[-1] - 0.015), xytext=(8.8, 4.02),
        fontsize=6.3, fontweight="bold", color=C_HFCS,
        arrowprops=dict(arrowstyle="->", color=C_HFCS, lw=0.95),
    )
    ax2.set_xlabel("Two-qubit Clifford move step $k$", fontsize=7.6)
    ax2.set_ylabel("Objective $\\mathcal{L} = \\bar{w}_{L_1} + 0.35\\,\\bar{w}_{\\mathrm{avg}}$", fontsize=7.5)
    ax2.set_xlim(-0.5, 20.5)
    ax2.set_ylim(3.96, 6.02)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)
    ax2.set_title("(b) Two-pass HFCS escape on 12q CO₂", pad=5, fontsize=8.0)
    ax2.legend(frameon=False, fontsize=6.4, loc="upper right", handlelength=1.6)

    # --- Panel (c): IBM heavy-hex lattice and 3-option pool ---
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis("off")
    ax3.set_title("(c) IBM heavy-hex lattice and 3-option pool", pad=5, fontsize=8.0)

    xs = np.linspace(0.55, 9.45, 9)
    y_r0, y_r1, y_r2 = 8.45, 6.20, 3.95
    coords = {}
    for c in range(9):
        coords[("r0", c)] = (xs[c], y_r0)
        coords[("r1", c)] = (xs[c], y_r1)
        coords[("r2", c)] = (xs[c], y_r2)
    for c in (0, 4, 8):
        coords[("b01", c)] = (xs[c], (y_r0 + y_r1) / 2.0)
    for c in (2, 6):
        coords[("b12", c)] = (xs[c], (y_r1 + y_r2) / 2.0)

    hh_edges = []
    for r in ("r0", "r1", "r2"):
        for c in range(8):
            hh_edges.append(((r, c), (r, c + 1)))
    for c in (0, 4, 8):
        hh_edges.append((("r0", c), ("b01", c)))
        hh_edges.append((("b01", c), ("r1", c)))
    for c in (2, 6):
        hh_edges.append((("r1", c), ("b12", c)))
        hh_edges.append((("b12", c), ("r2", c)))

    adj = {k: [] for k in coords}
    for u, v in hh_edges:
        adj[u].append(v)
        adj[v].append(u)
    assert all(not (len(adj[u]) == 3 and len(adj[v]) == 3) for u, v in hh_edges)
    girth = 999
    for s in coords:
        dist, par = {s: 0}, {s: None}
        q = deque([s])
        while q:
            u = q.popleft()
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    par[v] = u
                    q.append(v)
                elif par[u] != v:
                    girth = min(girth, dist[u] + dist[v] + 1)
    assert girth == 12

    for u, v in hh_edges:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ax3.plot([x1, x2], [y1, y2], color="#D0D3D4", lw=1.35, zorder=1)

    chain_nodes = [("r0", 0), ("b01", 0), ("r1", 0), ("r1", 1), ("r1", 2), ("b12", 2), ("r2", 2), ("r2", 1), ("r2", 0)]
    for i in range(len(chain_nodes) - 1):
        x1, y1 = coords[chain_nodes[i]]
        x2, y2 = coords[chain_nodes[i + 1]]
        ax3.plot([x1, x2], [y1, y2], color=C_JWF, lw=2.8, alpha=0.88, zorder=2)

    bfs_edges = [
        (("r1", 6), ("r1", 5)), (("r1", 5), ("r1", 4)), (("r1", 4), ("b01", 4)),
        (("r1", 6), ("r1", 7)), (("r1", 7), ("r1", 8)), (("r1", 8), ("b01", 8)),
        (("r1", 6), ("b12", 6)), (("b12", 6), ("r2", 6)),
    ]
    bfs_set = set()
    for u, v in bfs_edges:
        bfs_set.add(u)
        bfs_set.add(v)
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ax3.plot([x1, x2], [y1, y2], color=C_BONS, lw=2.8, alpha=0.88, zorder=2)

    chain_set = set(chain_nodes)
    for k, (nx, ny) in coords.items():
        if k in chain_set:
            fc, ec = C_JWF, "#005E44"
        elif k in bfs_set:
            fc, ec = C_BONS, "#422063"
        else:
            fc, ec = "#F2F3F4", "#99A3A4"
        ax3.scatter([nx], [ny], s=44, facecolor=fc, edgecolor=ec, lw=0.85, zorder=4)

    ax3.text(2.15, 9.42, "1D + MST (71% Seq)", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_JWF)
    ax3.text(7.85, 9.42, "BFS + MST (18% Seq)", ha="center", va="center", fontsize=6.5, fontweight="bold", color=C_BONS)

    # Clean frameless left-accent protocol summary
    ax3.add_patch(Rectangle((0.15, 0.35), 9.70, 2.75, facecolor="#F7F9FB", edgecolor="none", zorder=0))
    ax3.add_patch(Rectangle((0.15, 0.35), 0.16, 2.75, facecolor=C_SLATE, edgecolor="none", zorder=1))
    ax3.text(0.50, 2.86, "Symmetric routing + external TKET:", fontsize=6.8, fontweight="bold", color=C_SLATE, va="top")
    ax3.text(
        0.50, 2.12,
        "• Seq: Free SABRE, 1D+MST, BFS+MST (15 seeds)\n"
        "• In-pkg PN: QWC blocks on all 3 (Free wins 79%)\n"
        "• External TKET: PauliSimp + 5-seed SABRE",
        fontsize=6.3, color="#222222", va="top", linespacing=1.32,
    )

    fig.subplots_adjust(left=0.095, right=0.985, top=0.935, bottom=0.095)
    _save(fig, out_dir, "fig2_moves_pipeline_heavyhex")


def make_fig3(comp: dict, tket: dict, out_dir: Path):
    """Fig 3 (6.2 x 6.40 in):
       (a) Coefficient-weighted Pauli length w_L1 (11 active spaces, 5-seed mean +/- SD)
       (b) Taller, uncluttered IBM heavy-hex Sequential depth vs BK (5-seed mean for *)
       (c) ABSOLUTE 8-16q GM heavy-hex depth (x10^3) across Sequential MST, external TKET
           PauliSimp, and in-package QWC Pauli-net (shows both cross-compiler cost & ranking!)
    """
    benches = comp["benchmarks"]
    n_sys = len(benches)
    x = np.arange(n_sys)
    labels = [SHORT_MOL[b["molecule"]] for b in benches]
    stoch_set = set(comp.get("stochastic_5seed_methods", []))

    fig = plt.figure(figsize=(6.2, 6.40))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.00, 1.06, 0.96], hspace=0.58)
    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])
    ax3 = fig.add_subplot(gs[2])

    # --- Panel (a): w_L1 ---
    m_specs_a = [
        ("Bravyi-Kitaev", "BK", C_BK),
        ("HATT (Official)", "HATT", C_HATT),
        ("JW-Fiedler", "JW-Fiedler", C_JWF),
        ("HATT-Weighted", "HATT-Wtd.", C_HATTW),
        ("RSD-5Class (Best-5)", "pRSD-B5*", C_RSD),
        ("HFCS (Default)", "HFCS*", C_HFCS),
    ]
    w = 0.136
    for i, (mkey, mlbl, col) in enumerate(m_specs_a):
        if mkey in stoch_set:
            vals = [b["stochastic_5seed_spreads"][mkey]["w_L1_mean"] for b in benches]
            stds = [b["stochastic_5seed_spreads"][mkey]["w_L1_std"] for b in benches]
        else:
            vals = [b["methods"][mkey]["l1_weighted_pauli_weight"] for b in benches]
            stds = None
        off = (i - 2.5) * w
        ax1.bar(
            x + off, vals, width=w * 0.88, color=col, label=mlbl, edgecolor="white", linewidth=0.35, zorder=3,
            yerr=stds, error_kw=dict(ecolor="#222222", lw=0.6, capsize=1.0) if stds is not None else None,
        )
        if mkey == "HFCS (Default)":
            for idx_h, (xi, v) in enumerate(zip(x + off, vals)):
                s_h = stds[idx_h] if stds is not None else 0.0
                ax1.text(xi, v + s_h + 0.16, f"{v:.2f}", ha="center", va="bottom",
                         fontsize=6.8, fontweight="bold", color=C_HFCS, rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.2)
    ax1.set_ylabel("Coeff.-weighted\nlength ($\\bar{w}_{L_1}$)", fontsize=7.7)
    ax1.set_ylim(0, 7.65)
    ax1.axvline(6.5, color="#555555", linestyle=":", lw=0.9, zorder=2)
    ax1.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax1.set_title("(a) Coefficient-weighted Pauli length across 11 active spaces (5-seed ± SD for *)", pad=18, fontsize=8.0)
    ax1.legend(frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.005),
               fontsize=7.1, columnspacing=0.78, handlelength=1.05)

    # --- Panel (b): Taller, uncluttered Heavy-Hex Sequential Depth ---
    m_specs_b = [
        ("HATT (Official)", "HATT", C_HATT),
        ("Bonsai-HH (BFS)", "Bonsai-HH", C_BONS),
        ("JW-Fiedler", "JW-Fiedler", C_JWF),
        ("HATT-Weighted", "HATT-Wtd.", C_HATTW),
        ("RSD-5Class (Best-5)", "pRSD-B5*", C_RSD),
        ("HFCS (Default)", "HFCS*", C_HFCS),
    ]
    for i, (mkey, mlbl, col) in enumerate(m_specs_b):
        ratios, err_lo, err_hi = [], [], []
        for b in benches:
            dkey = "hh_full_seq" if b["full_hh_transpiled"] else "hh_top600_seq"
            bk_med = b["methods"]["Bravyi-Kitaev"][dkey]["dep_med"]
            if mkey in stoch_set:
                sp = b["stochastic_5seed_spreads"][mkey]
                mean_r = sp["hh_seq_dep_mean"] / bk_med
                run_rs = [r["hh_seq_dep"] / bk_med for r in sp["runs"]]
                ratios.append(mean_r)
                err_lo.append(max(0.0, mean_r - min(run_rs)))
                err_hi.append(max(0.0, max(run_rs) - mean_r))
            else:
                st = b["methods"][mkey][dkey]
                med = st["dep_med"] / bk_med
                ratios.append(med)
                err_lo.append(max(0.0, med - st["dep_q25"] / bk_med))
                err_hi.append(max(0.0, st["dep_q75"] / bk_med - med))
        off = (i - 2.5) * w
        ax2.bar(
            x + off, ratios, width=w * 0.88, color=col, label=mlbl,
            edgecolor="white", linewidth=0.35, zorder=3,
            yerr=[err_lo, err_hi], error_kw=dict(ecolor="#222222", lw=0.55, capsize=1.0),
        )
        if mkey == "HFCS (Default)":
            for idx_b, (xi, rv) in enumerate(zip(x + off, ratios)):
                top_y = rv + err_hi[idx_b] + 0.045
                ax2.text(
                    xi, top_y, f"{rv:.2f}", ha="center", va="bottom",
                    fontsize=6.6, fontweight="bold", color=C_HFCS, rotation=90, zorder=6,
                )

    ax2.axhline(1.0, color=C_BK, linestyle="--", linewidth=1.0, zorder=4, label="BK (=1.00)")
    ax2.axvline(6.5, color="#555555", linestyle="-.", linewidth=0.95, zorder=4)
    ax2.text(2.95, 1.56, "8–16q Full Seq (5-seed GM)\nHFCS* & pRSD-B5* 0.63×BK",
             ha="center", va="top", fontsize=6.3, fontweight="bold", color=C_SLATE, linespacing=1.22)
    ax2.text(8.78, 1.56, "20–24q Top-600 (5-seed GM)\npRSD-B5* 0.49, HATT-W 0.52, HFCS* 0.54",
             ha="center", va="top", fontsize=5.7, fontweight="bold", color=C_HFCS, linespacing=1.22)

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.2)
    ax2.set_ylabel("Heavy-hex depth / BK\n(5-seed mean for *)", fontsize=7.6)
    ax2.set_ylim(0, 1.62)
    ax2.set_yticks([0.0, 0.5, 1.0, 1.5])
    ax2.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax2.set_title("(b) IBM heavy-hex Sequential depth vs. BK (5-seed mean for *)", pad=18, fontsize=8.0)
    ax2.legend(frameon=False, ncol=7, loc="lower center", bbox_to_anchor=(0.5, 1.005),
               fontsize=6.7, columnspacing=0.45, handlelength=0.98)

    # --- Panel (c): ABSOLUTE 8-16q GM Heavy-Hex Depth (x10^3) Across Three Compilers ---
    full_b = [b for b in benches if b["full_hh_transpiled"]]
    tk_by_name = {s["molecule"]: s for s in tket["systems"]}
    tk_order = [
        ("RSD-5Class (Best-5)", "pRSD-B5*"),
        ("HFCS (Default)", "HFCS*"),
        ("SA-5Class (L)", "SA-5C*"),
        ("Yu-SA (Unr. 9-Class)", "Yu-9C*"),
        ("HFCS (Span-2 Local)", "Span-2"),
        ("Yu-SA (5-Class)", "Yu-5C*"),
        ("JW-Fiedler", "JW-F"),
        ("HATT-Weighted", "HATT-W"),
        ("HATT (Official)", "HATT"),
        ("Jordan-Wigner", "JW"),
        ("Bravyi-Kitaev", "BK"),
    ]
    def _gm_abs_k(mkey, kind):
        vals = []
        for b in full_b:
            if kind == "tket":
                v = tk_by_name[b["molecule"]]["methods"][mkey]["dep_med_mean"]
            elif mkey in stoch_set:
                v = b["stochastic_5seed_spreads"][mkey][f"hh_{kind}_dep_mean"]
            else:
                v = b["methods"][mkey][f"hh_full_{kind}"]["dep_med"]
            vals.append(v / 1000.0)
        return float(np.exp(np.mean(np.log(vals))))

    xc = np.arange(len(tk_order))
    wc = 0.25
    seq_k = [_gm_abs_k(k, "seq") for k, _ in tk_order]
    tk_k  = [_gm_abs_k(k, "tket") for k, _ in tk_order]
    pn_k  = [_gm_abs_k(k, "pn") for k, _ in tk_order]

    ax3.bar(xc - wc, seq_k, width=wc * 0.88, color=C_SLATE, edgecolor="white", lw=0.35, label="Sequential MST", zorder=3)
    ax3.bar(xc,      tk_k,  width=wc * 0.88, color=C_TEAL, edgecolor="white", lw=0.35, label="External TKET PauliSimp", zorder=3)
    ax3.bar(xc + wc, pn_k,  width=wc * 0.88, color=C_SILVER, edgecolor="white", lw=0.35, label="In-package QWC Pauli-net", zorder=3)

    ax3.axhline(seq_k[-1], color=C_BK, linestyle="--", lw=0.9, alpha=0.85, zorder=2, label=f"BK Seq ({seq_k[-1]:.1f}k)")

    for xi, tv, sv in zip(xc, tk_k, seq_k):
        ax3.text(xi, tv + 0.55, f"{tv:.1f}k", ha="center", va="bottom", fontsize=6.1, fontweight="bold",
                 color="#0E6655", zorder=6)

    ax3.set_xticks(xc)
    ax3.set_xticklabels([lbl for _, lbl in tk_order], fontsize=6.9)
    ax3.set_ylabel("8–16q absolute GM\ndepth ($\\times 10^3$)", fontsize=7.5)
    ax3.set_ylim(0, 29.5)
    ax3.set_yticks([0, 5, 10, 15, 20, 25])
    ax3.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax3.set_title("(c) Absolute 8–16q heavy-hex GM depth across compilers (TKET depth labeled)", pad=16, fontsize=7.8)
    ax3.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=6.6, columnspacing=0.65, handlelength=1.15)

    fig.subplots_adjust(left=0.125, right=0.988, top=0.935, bottom=0.055)
    _save(fig, out_dir, "fig3_11mol_weight_and_heavyhex")


def make_fig4(aer: dict, out_dir: Path):
    """Fig 5 in paper (6.2 x 4.85 in): Symmetric 5-seed IBM Heron r2 qDRIFT & ADAPT-VQE."""
    order = [
        ("HFCS (Default)", "HFCS*"),
        ("SA-5Class (L)", "SA-5C*"),
        ("RSD-5Class (Best-5)", "pRSD-B5*"),
        ("HATT-Weighted", "HATT-W"),
        ("JW-Fiedler", "JW-F"),
        ("Jordan-Wigner", "JW"),
        ("Bonsai-HH (BFS)", "Bonsai"),
        ("HATT (Official)", "HATT"),
        ("Yu-SA (5-Class)", "Yu-5C*"),
        ("Bravyi-Kitaev", "BK"),
        ("JKMN-Sibling", "JKMN"),
        ("Yu-SA (Unr. 9-Class)", "Yu-9C*"),
    ]
    aer_stoch = set(aer["OXA_8q"]["stochastic_5seed_aer_spreads"].keys())
    fig, axes = plt.subplots(2, 2, figsize=(6.2, 4.85), gridspec_kw={"hspace": 0.56, "wspace": 0.17})

    for col_i, (sys_key, sys_title) in enumerate([
        ("OXA_8q", "8q OXA-MA+CO₂"),
        ("LiH_10q", "10q LiH"),
    ]):
        sdata = aer[sys_key]["methods"]
        sps = aer[sys_key]["stochastic_5seed_aer_spreads"]
        x = np.arange(len(order))
        xlabels = [o[1] for o in order]
        w_b = 0.40

        ax = axes[0, col_i]
        br_m, br_lo, br_hi, ln_m, ln_lo, ln_hi = [], [], [], [], [], []
        for k, _ in order:
            if k in aer_stoch:
                sp = sps[k]
                bm, lm = sp["qdrift_branched_fid_mean"], sp["qdrift_linear_fid_mean"]
                br_m.append(bm); br_lo.append(bm - sp["qdrift_branched_fid_min"]); br_hi.append(sp["qdrift_branched_fid_max"] - bm)
                ln_m.append(lm); ln_lo.append(lm - sp["qdrift_linear_fid_min"]); ln_hi.append(sp["qdrift_linear_fid_max"] - lm)
            else:
                qb, ql = sdata[k]["qdrift_branched"], sdata[k]["qdrift_linear"]
                bm, lm = qb["noisy_state_fidelity_mean"], ql["noisy_state_fidelity_mean"]
                hb, hl = qb["noisy_state_fidelity_ci95"][1] - bm, ql["noisy_state_fidelity_ci95"][1] - lm
                br_m.append(bm); br_lo.append(hb); br_hi.append(hb)
                ln_m.append(lm); ln_lo.append(hl); ln_hi.append(hl)

        ax.bar(x - w_b / 2, br_m, yerr=[br_lo, br_hi], width=w_b, color=C_HFCS, edgecolor="white", lw=0.35,
               error_kw=dict(ecolor="#222222", lw=0.65, capsize=1.2), label="Branched", zorder=3)
        ax.bar(x + w_b / 2, ln_m, yerr=[ln_lo, ln_hi], width=w_b, color=C_HATTW, edgecolor="white", lw=0.35,
               error_kw=dict(ecolor="#222222", lw=0.65, capsize=1.2), label="1D Chain", zorder=3)

        for xi, bm, bhi in zip(x, br_m, br_hi):
            ax.text(xi - w_b / 2, bm + bhi + 0.028, f"{bm:.2f}", ha="center", va="bottom",
                    fontsize=6.8, color="#004C78", fontweight="bold", rotation=90)

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7.0, rotation=44, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 1.25)
        ax.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
        if col_i == 0:
            ax.set_ylabel("Noisy qDRIFT fidelity\n(5-seed range* / 95% CI)", fontsize=7.4)
        ax.set_title(f"({'a' if col_i == 0 else 'b'}) qDRIFT: {sys_title}", pad=5, fontsize=8.2)
        ax.legend(frameon=False, fontsize=6.6, loc="upper right", ncol=2, handlelength=1.0, columnspacing=0.6)

        axv = axes[1, col_i]
        v_br, v_blo, v_bhi, v_ln, v_llo, v_lhi = [], [], [], [], [], []
        for k, _ in order:
            if k in aer_stoch:
                sp = sps[k]
                bm, lm = sp["vqe_branched_trex_mean"], sp["vqe_linear_trex_mean"]
                v_br.append(bm); v_blo.append(bm - sp["vqe_branched_trex_min"]); v_bhi.append(sp["vqe_branched_trex_max"] - bm)
                v_ln.append(lm); v_llo.append(lm - sp["vqe_linear_trex_min"]); v_lhi.append(sp["vqe_linear_trex_max"] - lm)
            else:
                bm = sdata[k]["vqe_branched"]["trex_rich_zne_mHa"]
                lm = sdata[k]["vqe_linear"]["trex_rich_zne_mHa"]
                v_br.append(bm); v_blo.append(0.0); v_bhi.append(0.0)
                v_ln.append(lm); v_llo.append(0.0); v_lhi.append(0.0)
        gap = aer[sys_key]["corr_gap_mHa"]

        axv.bar(x - w_b / 2, v_br, yerr=[v_blo, v_bhi], width=w_b, color="#2B5B84", edgecolor="white", lw=0.35,
                error_kw=dict(ecolor="#111111", lw=0.65, capsize=1.2), label="Branched (TREX ZNE)", zorder=3)
        axv.bar(x + w_b / 2, v_ln, yerr=[v_llo, v_lhi], width=w_b, color="#E69F00", edgecolor="white", lw=0.35,
                error_kw=dict(ecolor="#111111", lw=0.65, capsize=1.2), label="1D Chain (TREX ZNE)", zorder=3)
        axv.axhline(gap, color=C_RED, linestyle="--", lw=1.05, zorder=4, label=f"Corr. gap ({gap:.1f} mHa)")

        ymax = 148 if col_i == 0 else 94
        for xi, vb, bhi, vl, lhi in zip(x, v_br, v_bhi, v_ln, v_lhi):
            axv.text(
                xi - w_b / 2, vb + bhi + ymax * 0.025, f"{vb:.0f}", ha="center", va="bottom",
                fontsize=6.5, color="#1B3B5A", fontweight="bold", rotation=90, zorder=6,
            )
            axv.text(
                xi + w_b / 2, vl + lhi + ymax * 0.025, f"{vl:.0f}", ha="center", va="bottom",
                fontsize=6.5, color="#8E5B00", rotation=90, zorder=6,
            )

        axv.set_xticks(x)
        axv.set_xticklabels(xlabels, fontsize=7.0, rotation=44, ha="right", rotation_mode="anchor")
        axv.set_ylim(0, ymax)
        axv.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
        if col_i == 0:
            axv.set_ylabel("Routed VQE error (mHa)\n(bars: 5-seed mean ± range*)", fontsize=7.3)
        axv.set_title(f"({'c' if col_i == 0 else 'd'}) ADAPT-VQE (ZNE): {sys_title}", pad=5, fontsize=8.2)
        axv.legend(frameon=False, fontsize=6.4, loc="upper left", handlelength=1.1)

    fig.subplots_adjust(left=0.12, right=0.988, top=0.93, bottom=0.12)
    _save(fig, out_dir, "fig4_heron_qdrift_and_vqe")


def make_fig5(comp: dict, aer: dict, tket: dict, out_dir: Path):
    """Fig 4 in paper (6.2 x 5.65 in):
       (a) Exact Z2 qubit tapering
       (b) Sensitivity to alpha_avg
       (c) 8-workload x 7-encoding annotated performance heatmap (100% programmatic from JSON!)
    """
    fig = plt.figure(figsize=(6.2, 5.80))
    ax1 = fig.add_axes([0.095, 0.635, 0.395, 0.305])
    ax2 = fig.add_axes([0.595, 0.635, 0.305, 0.305])
    ax3 = fig.add_axes([0.275, 0.035, 0.705, 0.395])

    benches = comp["benchmarks"]
    full_b = [b for b in benches if b["full_hh_transpiled"]]
    big_b = [b for b in benches if not b["full_hh_transpiled"]]
    stoch_set = set(comp.get("stochastic_5seed_methods", []))
    aer_stoch = set(aer["OXA_8q"]["stochastic_5seed_aer_spreads"].keys())

    # --- Panel (a): Z2 tapering ---
    x = np.arange(len(full_b))
    t_labels = [
        f"{SHORT_MOL[b['molecule']].splitlines()[0]} {b['n_qubits']}→{b['methods']['HFCS (Default)']['z2_tapering']['n_qubits_tapered']}"
        for b in full_b
    ]
    tap_m = [
        ("Bravyi-Kitaev", "BK", C_BK),
        ("HATT (Official)", "HATT", C_HATT),
        ("Yu-SA (5-Class)", "Yu-SA 5C*", C_YUSA5),
        ("SA-5Class (L)", "SA-5C*", C_RSD),
        ("HFCS (Default)", "HFCS*", C_HFCS),
    ]
    w = 0.16
    for i, (mkey, mlbl, col) in enumerate(tap_m):
        if mkey in stoch_set:
            vals = [b["stochastic_5seed_spreads"][mkey]["z2_w_L1_mean"] for b in full_b]
        else:
            vals = [b["methods"][mkey]["z2_tapering"]["w_L1"] for b in full_b]
        ax1.bar(x + (i - 2.0) * w, vals, width=w * 0.90, color=col, label=mlbl, edgecolor="white", lw=0.35, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=7.0, rotation=34, ha="right", rotation_mode="anchor")
    ax1.set_xlabel("Active space ($n\\to n'$ qubits)", fontsize=7.4, labelpad=2)
    ax1.set_ylabel("Post-tapering $\\bar{w}_{L_1}$", fontsize=7.8)
    ax1.set_ylim(0, 6.85)
    ax1.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
    ax1.set_title("(a) Exact $\\mathbb{Z}_2$ qubit tapering", pad=5, fontsize=8.2)
    ax1.legend(frameon=False, ncol=3, fontsize=6.6, loc="upper left", columnspacing=0.45, handlelength=0.95)

    # --- Panel (b): alpha_avg sensitivity ---
    sw = comp["alpha_sensitivity_sweep"]
    alphas = [float(k) for k in sw.keys()]
    ax_idx = np.arange(len(alphas))
    seq_d = [sw[str(a)]["gmean_seq_depth"] / 1000.0 for a in alphas]
    wl1s = [sw[str(a)]["gmean_wL1"] for a in alphas]

    l1 = ax2.plot(ax_idx, seq_d, "-o", color=C_HFCS, lw=1.7, ms=4.5, label="Seq depth ($\\times 10^3$)")
    ax2.scatter([3], [seq_d[3]], s=74, color=C_BK, zorder=5, edgecolor="black", lw=0.75)
    ax2.annotate(
        "Default ($\\alpha=0.35$)",
        xy=(3, seq_d[3] + 0.03), xytext=(2.42, max(seq_d) - 0.14),
        ha="center", fontsize=6.9, fontweight="bold", color=C_BK,
        arrowprops=dict(arrowstyle="->", color=C_BK, lw=1.0),
    )
    ax2.set_xticks(ax_idx)
    ax2.set_xticklabels([f"{a:g}" for a in alphas], fontsize=7.2)
    ax2.set_xlabel("Weight parameter $\\alpha_{\\mathrm{avg}}$", fontsize=7.4, labelpad=3)
    ax2.set_ylabel("4-sys Seq depth ($\\times 10^3$)", color=C_HFCS, fontsize=7.5)
    ax2.tick_params(axis="y", labelcolor=C_HFCS)
    ax2.set_ylim(min(seq_d) - 0.16, max(seq_d) + 0.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    l2 = ax2r.plot(ax_idx, wl1s, "--s", color=C_JWF, lw=1.45, ms=4.0, label="4-sys $\\bar{w}_{L_1}$")
    ax2r.set_ylabel("4-sys 3-seed $\\bar{w}_{L_1}$", color=C_JWF, fontsize=7.5)
    ax2r.tick_params(axis="y", labelcolor=C_JWF)
    ax2r.set_ylim(min(wl1s) - 0.025, max(wl1s) + 0.045)
    ax2.set_title("(b) Sensitivity to $\\alpha_{\\mathrm{avg}}$", pad=5, fontsize=8.2)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=6.6, loc="upper left")

    # --- Panel (c): 9-Workload x 8-Encoding Annotated Winner Heatmap ---
    cols = [
        ("HFCS (Default)", "HFCS*"),
        ("RSD-5Class (Best-5)", "pRSD-B5*"),
        ("SA-5Class (L)", "SA-5C*"),
        ("Yu-SA (5-Class)", "Yu-5C*"),
        ("HATT-Weighted", "HATT-W"),
        ("JW-Fiedler", "JW-F"),
        ("Jordan-Wigner", "JW"),
        ("Bravyi-Kitaev", "BK"),
    ]

    def _gm_ratio(k, field, subset):
        vals = []
        for b in subset:
            if field == "w_L1":
                v = b["stochastic_5seed_spreads"][k]["w_L1_mean"] if k in stoch_set else b["methods"][k]["l1_weighted_pauli_weight"]
                bk = b["methods"]["Bravyi-Kitaev"]["l1_weighted_pauli_weight"]
            elif field == "qwc":
                v = b["stochastic_5seed_spreads"][k]["qwc_mean"] if k in stoch_set else b["methods"][k]["qwc_measurement_groups"]
                bk = b["methods"]["Bravyi-Kitaev"]["qwc_measurement_groups"]
            elif field == "z2":
                v = b["stochastic_5seed_spreads"][k]["z2_w_L1_mean"] if k in stoch_set else b["methods"][k]["z2_tapering"]["w_L1"]
                bk = b["methods"]["Bravyi-Kitaev"]["z2_tapering"]["w_L1"]
            elif field == "full_seq":
                v = b["stochastic_5seed_spreads"][k]["hh_seq_dep_mean"] if k in stoch_set else b["methods"][k]["hh_full_seq"]["dep_med"]
                bk = b["methods"]["Bravyi-Kitaev"]["hh_full_seq"]["dep_med"]
            elif field == "t600_seq":
                v = b["stochastic_5seed_spreads"][k]["hh_seq_dep_mean"] if k in stoch_set else b["methods"][k]["hh_top600_seq"]["dep_med"]
                bk = b["methods"]["Bravyi-Kitaev"]["hh_top600_seq"]["dep_med"]
            elif field == "t200_seq":
                v = b["methods"][k]["hh_top200_seq"]["dep_med"]
                bk = b["methods"]["Bravyi-Kitaev"]["hh_top200_seq"]["dep_med"]
            else:
                raise ValueError(field)
            vals.append(v / bk)
        return float(np.exp(np.mean(np.log(vals))))

    def _qdrift_mean4(k):
        vals = []
        for sk in ("OXA_8q", "LiH_10q"):
            for topo in ("qdrift_branched", "qdrift_linear"):
                if k in aer_stoch:
                    vals.append(aer[sk]["stochastic_5seed_aer_spreads"][k][f"{topo}_fid_mean"])
                else:
                    vals.append(aer[sk]["methods"][k][topo]["noisy_state_fidelity_mean"])
        return float(np.mean(vals))

    def _vqe_mean4(k, kind):
        vals = []
        for sk in ("OXA_8q", "LiH_10q"):
            for topo in ("vqe_branched", "vqe_linear"):
                if k in aer_stoch:
                    vals.append(aer[sk]["stochastic_5seed_aer_spreads"][k][f"{topo}_{kind}_mean"])
                else:
                    key = "trex_rich_zne_mHa" if kind == "trex" else "ro_rich_zne_mHa"
                    vals.append(aer[sk]["methods"][k][topo][key])
        return float(np.mean(vals))

    # Build (row_label, raw_values, higher_is_better, fmt_fn, tol_tie)
    rows_spec = [
        ("Coeff. weight $\\bar{w}_{L_1}$ (×BK)", [_gm_ratio(k, "w_L1", benches) for k, _ in cols], False, lambda v: f"{v:.2f}", 0.005),
        ("8–16q Full Seq depth (×BK)", [_gm_ratio(k, "full_seq", full_b) for k, _ in cols], False, lambda v: f"{v:.2f}", 0.005),
        ("8–16q External TKET (×BK)", [tket["geom_mean_vs_bk"][k]["dep_ratio"] for k, _ in cols], False, lambda v: f"{v:.2f}", 0.005),
        ("20–24q Top-600 Seq (×BK)", [_gm_ratio(k, "t600_seq", big_b) for k, _ in cols], False, lambda v: f"{v:.2f}", 0.005),
        ("20–24q Top-200 Seq (×BK)", [_gm_ratio(k, "t200_seq", big_b) for k, _ in cols], False, lambda v: f"{v:.2f}", 0.005),
        ("QWC / $\\mathbb{Z}_2$ tapering (×BK)", [0.5 * (_gm_ratio(k, "qwc", benches) + _gm_ratio(k, "z2", full_b)) for k, _ in cols], False, None, 0.005),
        ("qDRIFT fidelity (4-panel ↑)", [_qdrift_mean4(k) for k, _ in cols], True, lambda v: f"{v:.3f}", 0.007),
        ("VQE ideal-TREX (4-panel mHa)", [_vqe_mean4(k, "trex") for k, _ in cols], False, lambda v: f"{v:.1f}", 0.15),
        ("VQE raw-RO (4-panel mHa)", [_vqe_mean4(k, "ro") for k, _ in cols], False, lambda v: f"{v:.0f}", 0.6),
    ]
    qwc_vals = [_gm_ratio(k, "qwc", benches) for k, _ in cols]
    z2_vals = [_gm_ratio(k, "z2", full_b) for k, _ in cols]

    n_rows, n_cols = len(rows_spec), len(cols)
    score_mat = np.zeros((n_rows, n_cols), dtype=float)
    cell_texts = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    is_best = [[False for _ in range(n_cols)] for _ in range(n_rows)]

    for ri, (rlbl, vals, hib, fmt_fn, tie_tol) in enumerate(rows_spec):
        arr = np.array(vals, dtype=float)
        vmin, vmax = float(np.min(arr)), float(np.max(arr))
        span = max(vmax - vmin, 1e-9)
        best_v = vmax if hib else vmin
        for ci, v in enumerate(vals):
            # 1.0 = best (deep teal), 0.0 = worst (soft sand)
            norm = (v - vmin) / span if hib else (vmax - v) / span
            score_mat[ri, ci] = norm
            win = abs(v - best_v) <= tie_tol
            is_best[ri][ci] = win
            if fmt_fn is None:
                txt = f"{qwc_vals[ci]:.2f}/{z2_vals[ci]:.2f}"
            else:
                txt = fmt_fn(v)
            cell_texts[ri][ci] = f"{txt}★" if win else txt

    cmap = LinearSegmentedColormap.from_list("pub_teal", ["#F6F1EA", "#DCEEEB", "#7BC2B5", "#197B6C", "#0D5C53"])
    ax3.imshow(score_mat, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)
    for ri in range(n_rows):
        for ci in range(n_cols):
            val_s = score_mat[ri, ci]
            tc = "#FFFFFF" if val_s >= 0.68 else "#1F2D3D"
            ax3.text(
                ci, ri, cell_texts[ri][ci], ha="center", va="center",
                fontsize=6.1 if fmt_fn is not None else 5.2,
                fontweight="bold" if is_best[ri][ci] else "normal",
                color=tc,
            )

    # Crisp white cell gridlines
    ax3.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax3.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax3.grid(which="minor", color="white", linestyle="-", linewidth=1.35)
    ax3.tick_params(axis="both", which="both", length=0)
    for sp in ax3.spines.values():
        sp.set_visible(False)

    ax3.set_xticks(range(n_cols))
    ax3.set_xticklabels([c[1] for c in cols], fontsize=6.6, fontweight="bold")
    ax3.xaxis.tick_top()
    ax3.tick_params(axis="x", which="both", length=0, pad=3)
    ax3.set_yticks(range(n_rows))
    ax3.set_yticklabels([r[0] for r in rows_spec], fontsize=6.8)
    ax3.tick_params(axis="y", which="both", length=0, pad=4)

    fig.text(
        0.50, 0.497,
        "(c) Workload-to-encoding performance matrix (all eight displayed encodings guarantee 0 HF-CZ)",
        ha="center", va="center", fontsize=7.5, fontweight="bold", color="#111111",
    )
    fig.text(
        0.50, 0.468,
        "Row-normalized shading (darker teal = better within row); ★ = best displayed (qDRIFT: no-sig.-diff. top tier)",
        ha="center", va="center", fontsize=6.4, color="#444444",
    )

    _save(fig, out_dir, "fig5_tapering_alpha_and_guide")


def main():
    parser = argparse.ArgumentParser(description="Generate all 5 Springer QIP single-column figures from JSON.")
    parser.add_argument("--comp-json", type=Path, default=DATA / "v3_comprehensive_benchmarks.json")
    parser.add_argument("--aer-json", type=Path, default=DATA / "v3_routed_noise_and_qdrift.json")
    parser.add_argument("--tket-json", type=Path, default=DATA / "v3_tket_pauli_network.json")
    parser.add_argument("--out-dir", type=Path, default=HERE / "reproduced_qip_figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    comp = json.loads(args.comp_json.read_text())
    aer = json.loads(args.aer_json.read_text())
    tket = json.loads(args.tket_json.read_text())

    make_fig1(comp, args.out_dir)
    make_fig2(comp, args.out_dir)
    make_fig3(comp, tket, args.out_dir)
    make_fig4(aer, args.out_dir)
    make_fig5(comp, aer, tket, args.out_dir)
    print(f"Generated all 5 redesigned Springer QIP vector PDF + PNG figures in {args.out_dir}")


if __name__ == "__main__":
    main()
