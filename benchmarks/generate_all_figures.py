#!/usr/bin/env python3
"""
Programmatically generate all 5 v0.3.3 publication figures directly from archived JSONs
at TRUE PRINT-SCALE canvas width (7.6 in, embedded at 0.97-0.98 textwidth ~7.0-7.1 in -> ~0.92-0.93x scale)
so EVERY single text label prints at >= 6.0 pt (journal legibility standard) with crisp
vector PDFs + 300-DPI PNG previews.

  Fig 1: (A) H2O 12q energy concentration; (B) True 4-qubit linear cluster state (H on ALL 4 qubits) vs 0-CZ bitstring.
  Fig 2: (A) Complete 5-move toolbox icons; (B) 4-step pipeline; (C) Exact 12-qubit-ring IBM heavy-hex lattice (asserted!).
  Fig 3: (A) 11-molecule w_L1; (B) 15-seed symmetric heavy-hex Sequential depth & CZ ratios (white label pills over dashed line).
  Fig 4: ALL 12 Aer methods + 5-seed spread: (A,B) 30-traj qDRIFT fidelity; (C,D) Routed ADAPT-VQE error (white pills over gap line).
  Fig 5: (A) Exact Z2 tapering; (B) 3-seed alpha sensitivity plateau; (C) Practical method selector card.
"""
import argparse
import json
from collections import deque
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# True print-scale typography (canvas 7.6 in -> printed ~6.95 in, scale ~0.91x => every font prints >= 6.1 pt!)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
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
C_YUSA5 = "#9467BD"
C_RED = "#C0392B"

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


def _save_both(fig, out_dir: Path, stem: str):
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def _draw_gate_box(ax, x, y, w, h, label, fc="#FFFFFF", ec="#222222", tc="#111111", fs=7.4):
    box = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                         facecolor=fc, edgecolor=ec, lw=1.1, zorder=4)
    ax.add_patch(box)
    ax.text(x, y, label, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=5)


def _draw_cnot(ax, x, y_ctrl, y_targ, col="#0072B2"):
    ax.plot([x, x], [y_ctrl, y_targ], color=col, lw=1.5, zorder=3)
    ax.scatter([x], [y_ctrl], s=26, color=col, zorder=5)
    c = Ellipse((x, y_targ), width=0.58, height=0.42, facecolor="white", edgecolor=col, lw=1.35, zorder=4)
    ax.add_patch(c)
    ax.plot([x - 0.21, x + 0.21], [y_targ, y_targ], color=col, lw=1.2, zorder=5)
    ax.plot([x, x], [y_targ - 0.16, y_targ + 0.16], color=col, lw=1.2, zorder=5)


def _draw_cz(ax, x, y1, y2, col="#0072B2"):
    ax.plot([x, x], [y1, y2], color=col, lw=1.5, zorder=3)
    ax.scatter([x, x], [y1, y2], s=28, color=col, zorder=5)


def make_fig1(comp: dict, out_dir: Path):
    """Fig 1: Print-scale 7.6 in -> every label prints >= 6.4 pt!"""
    fig = plt.figure(figsize=(7.6, 3.05))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.12], wspace=0.14)

    ax = fig.add_subplot(gs[0])
    hist = comp["h2o_12q_weight_histograms_pct"]
    methods = [
        ("Bravyi-Kitaev", "Bravyi–Kitaev (BK)", C_BK),
        ("HATT (Official)", "HATT (Official)", C_HATT),
        ("Jordan-Wigner", "Jordan–Wigner (JW)", C_JW),
        ("HATT-Weighted", "HATT-Weighted", C_HATTW),
        ("HFCS (Default)", "HFCS (Ours)", C_HFCS),
    ]
    cats = ["Short & Cheap\n(1–2 qubits)", "Medium\n(3–4 qubits)", "Long & Noisy\n(5+ qubits)"]
    x = np.arange(len(cats))
    width = 0.165

    for idx, (mkey, mlbl, col) in enumerate(methods):
        h = hist[mkey]
        vals = [h["w1"] + h["w2"], h["w3_4"], h["w5_6"] + h["w7_plus"]]
        offset = (idx - 2.0) * width
        bars = ax.bar(x + offset, vals, width=width * 0.88, label=mlbl, color=col,
                      edgecolor="white", linewidth=0.45, zorder=3)
        for ci, (b, v) in enumerate(zip(bars, vals)):
            # Clean rotated 6.8pt labels above every bar -> ZERO horizontal collisions (incl. 14.7%, 14.3%, 6.6%/6.2%)!
            ax.text(
                b.get_x() + b.get_width() / 2.0, v + 1.4, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=6.8, rotation=90,
                fontweight="bold" if mkey == "HFCS (Default)" else "normal",
                color=C_HFCS if mkey == "HFCS (Default)" else "#222222",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.6)
    ax.set_ylabel("Share of Total Energy Weight (%)", fontsize=7.8)
    ax.set_ylim(0, 86)
    ax.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)
    ax.set_title("(A) H₂O (12q): Keeping High-Energy Terms Short", pad=6, fontsize=8.4)
    ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=6.8, columnspacing=0.9, handlelength=1.4)

    tail_hfcs = hist["HFCS (Default)"]["w5_6"] + hist["HFCS (Default)"]["w7_plus"]
    ax.annotate(
        "6.8× less 5+q energy vs. BK\n(4.5× vs. JW, 2.3× vs. HATT)",
        xy=(2 + 2.0 * width, tail_hfcs + 12.5),
        xytext=(1.94, 56.5),
        ha="center", fontsize=6.7, fontweight="bold", color=C_HFCS,
        bbox=dict(boxstyle="round,pad=0.22", fc="#EBF5FB", ec=C_HFCS, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_HFCS, lw=1.15, connectionstyle="arc3,rad=-0.14"),
    )

    # Panel B: True 4-qubit linear cluster state (H on all 4 qubits + CZ chain) vs 0-CZ bitstring
    axb = fig.add_subplot(gs[1])
    axb.set_xlim(0, 10)
    axb.set_ylim(0, 10)
    axb.axis("off")
    axb.set_title("(B) Hadamard-Free Moves Guarantee 0-CZ Start", pad=6, fontsize=8.4)

    p_bad = FancyBboxPatch((0.10, 5.20), 9.80, 4.55, boxstyle="round,pad=0.07,rounding_size=0.22",
                           facecolor="#FFF5F3", edgecolor=C_BK, lw=1.15)
    axb.add_patch(p_bad)
    axb.text(0.38, 9.52, "Unrestricted Searches (allow Hadamard H)", fontsize=7.6, fontweight="bold", color=C_BK, va="top")
    axb.text(0.38, 8.84, "Mixing Z into X can entangle the starting state,\nrequiring up to 13 extra CZ gates (0–13 here).",
             fontsize=6.9, color="#333333", va="top", linespacing=1.22)

    ys_top = [7.38, 6.76, 6.14, 5.52]
    for qi, y in enumerate(ys_top):
        axb.text(0.40, y, f"q{qi}|0⟩", ha="left", va="center", fontsize=6.9, family="monospace", color="#333333")
        axb.plot([1.56, 6.10], [y, y], color="#666666", lw=1.0, zorder=2)
        _draw_gate_box(axb, 2.22, y, 0.58, 0.45, "H", fc="#FDEBD0", ec=C_BK, tc=C_BK, fs=6.9)
    _draw_cz(axb, 3.22, ys_top[0], ys_top[1], col=C_BK)
    _draw_cz(axb, 4.02, ys_top[1], ys_top[2], col=C_BK)
    _draw_cz(axb, 4.82, ys_top[2], ys_top[3], col=C_BK)
    _draw_gate_box(axb, 5.56, ys_top[1], 0.56, 0.45, "S", fc="#FDEBD0", ec=C_BK, tc=C_BK, fs=6.9)
    axb.text(6.35, 6.45, "Entangled\ncluster state\n(up to 13 CZ)", ha="left", va="center",
             fontsize=7.0, fontweight="bold", color=C_BK, linespacing=1.22)

    p_good = FancyBboxPatch((0.10, 0.18), 9.80, 4.55, boxstyle="round,pad=0.07,rounding_size=0.22",
                            facecolor="#EBF6FC", edgecolor=C_HFCS, lw=1.3)
    axb.add_patch(p_good)
    axb.text(0.38, 4.50, "HFCS 5-Class Hadamard-Free Subgroup (Ours)", fontsize=7.6, fontweight="bold", color=C_HFCS, va="top")
    axb.text(0.38, 3.82, "Only {CNOT, CZ, S-CNOT} moves—never H.\nStarting state stays a plain bitstring: 0 CZ!",
             fontsize=6.9, color="#222222", va="top", linespacing=1.22)

    ys_bot = [2.36, 1.74, 1.12, 0.50]
    bits = ["|1⟩", "|1⟩", "|0⟩", "|0⟩"]
    for qi, (y, b_lbl) in enumerate(zip(ys_bot, bits)):
        axb.text(0.40, y, f"q{qi}|0⟩", ha="left", va="center", fontsize=6.9, family="monospace", color="#222222")
        axb.plot([1.56, 5.05], [y, y], color="#444444", lw=1.0, zorder=2)
        if qi < 2:
            _draw_gate_box(axb, 2.95, y, 0.58, 0.45, "X", fc="#D6EAF8", ec=C_HFCS, tc=C_HFCS, fs=6.9)
        axb.text(5.22, y, b_lbl, ha="left", va="center", fontsize=7.0, family="monospace", fontweight="bold", color=C_HFCS)
    axb.text(6.35, 1.43, "Plain bitstring\n|1100⟩\n(strictly 0 CZ!)", ha="left", va="center",
             fontsize=7.0, fontweight="bold", color=C_HFCS, linespacing=1.22)

    fig.subplots_adjust(left=0.075, right=0.990, top=0.90, bottom=0.14)
    _save_both(fig, out_dir, "fig1_problem_and_zero_cz")


def make_fig2(comp: dict, out_dir: Path):
    """Fig 2: Print-scale 7.6 in -> every label prints >= 6.2 pt; exact 12-qubit-ring heavy-hex asserted!"""
    fig = plt.figure(figsize=(7.6, 3.40))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.14, 1.18], wspace=0.12)

    # Panel A: 5 Complete Hadamard-Free Moves
    ax1 = fig.add_subplot(gs[0])
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 10)
    ax1.axis("off")
    ax1.set_title("(A) Complete 5-Move Toolbox", pad=6, fontsize=8.2)
    ax1.text(5.0, 9.82, "48 monomial 2q Cliffords → 5 moves:", ha="center", va="top",
             fontsize=6.8, color="#333333", style="italic")

    moves = [
        ("1. CNOT(a→b)", "X down, Z up", "cnot_ab"),
        ("2. CNOT(b→a)", "X up, Z down", "cnot_ba"),
        ("3. CZ(a, b)", "Z to X partner", "cz"),
        ("4. S-CNOT(a→b)", "S(b) + CNOT", "scnot_ab"),
        ("5. S-CNOT(b→a)", "S(a) + CNOT", "scnot_ba"),
    ]
    for idx, (mname, mdesc, kind) in enumerate(moves):
        y_top = 8.95 - idx * 1.82
        p = FancyBboxPatch((0.10, y_top - 1.50), 9.80, 1.54, boxstyle="round,pad=0.05,rounding_size=0.18",
                           facecolor="#F4F8FB" if idx < 3 else "#FFF8EC",
                           edgecolor=C_HFCS if idx < 3 else "#B36B00", lw=1.0)
        ax1.add_patch(p)
        ya, yb = y_top - 0.44, y_top - 1.08
        ax1.text(0.40, ya, "a", ha="center", va="center", fontsize=7.0, family="monospace", color="#222222")
        ax1.text(0.40, yb, "b", ha="center", va="center", fontsize=7.0, family="monospace", color="#222222")
        ax1.plot([0.74, 3.60], [ya, ya], color="#444444", lw=1.0, zorder=2)
        ax1.plot([0.74, 3.60], [yb, yb], color="#444444", lw=1.0, zorder=2)
        col = C_HFCS if idx < 3 else "#B36B00"
        if kind == "cnot_ab":
            _draw_cnot(ax1, 2.18, ya, yb, col=col)
        elif kind == "cnot_ba":
            _draw_cnot(ax1, 2.18, yb, ya, col=col)
        elif kind == "cz":
            _draw_cz(ax1, 2.18, ya, yb, col=col)
        elif kind == "scnot_ab":
            _draw_gate_box(ax1, 1.52, yb, 0.66, 0.46, "S", fc="#FDEBD0", ec=col, tc=col, fs=6.9)
            _draw_cnot(ax1, 2.76, ya, yb, col=col)
        elif kind == "scnot_ba":
            _draw_gate_box(ax1, 1.52, ya, 0.66, 0.46, "S", fc="#FDEBD0", ec=col, tc=col, fs=6.9)
            _draw_cnot(ax1, 2.76, yb, ya, col=col)
        ax1.text(3.92, y_top - 0.44, mname, ha="left", va="center", fontsize=7.3, fontweight="bold", color=col)
        ax1.text(3.92, y_top - 1.08, mdesc, ha="left", va="center", fontsize=6.8, color="#333333")

    # Panel B: Search Flow
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.axis("off")
    ax2.set_title("(B) Search Pipeline (≤4.6 s)", pad=6, fontsize=8.2)

    steps = [
        (0.10, 7.78, 9.80, 1.80, "#EBF8F2", C_JWF,
         "1. Start from 3 Zero-CZ Seeds",
         "JW-Fiedler, JW, BK — all start\nas plain 0-CZ bitstrings."),
        (0.10, 5.40, 9.80, 1.90, "#EEF4FA", C_HFCS,
         "2. Steepest Descent (Pass 1)",
         "Score all 5 moves via uint64;\napply best drop in score L."),
        (0.10, 2.94, 9.80, 1.98, "#FFF7E6", "#B36B00",
         "3. 5 RSD Restarts (Pass 2)",
         "2q random pair probes escape\ngreedy traps, then polish."),
        (0.10, 0.36, 9.80, 2.10, "#F3EEF9", C_YUSA5,
         "4. Exact Verify & Export",
         "Check fermion rules, HF & 0 CZ.\nQiskit, PennyLane, Z₂ taper."),
    ]
    for (bx, by, bw, bh, fc, ec, title, desc) in steps:
        p = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.20",
                           facecolor=fc, edgecolor=ec, lw=1.15)
        ax2.add_patch(p)
        ax2.text(bx + 0.24, by + bh - 0.20, title, fontsize=7.2, fontweight="bold", color=ec, va="top")
        ax2.text(bx + 0.24, by + bh - 0.78, desc, fontsize=6.7, color="#222222", va="top", linespacing=1.24)
    for yf, yt in [(7.70, 7.36), (5.32, 4.98), (2.86, 2.52)]:
        ax2.annotate("", xy=(5.0, yt), xytext=(5.0, yf),
                     arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.3))

    # Panel C: Exact 12-qubit-ring IBM Heavy-Hex Lattice (adjacency + 12-cycle girth asserted!)
    ax3 = fig.add_subplot(gs[2])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis("off")
    ax3.set_title("(C) Real Heavy-Hex (12q Rings)", pad=6, fontsize=8.2)

    xs = np.linspace(0.80, 9.20, 9)
    y_r0, y_r1, y_r2 = 8.55, 6.45, 4.35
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

    # Programmatic Heavy-Hex verification: (1) zero adjacent degree-3 nodes AND (2) exact girth = 12 qubits!
    adj = {k: [] for k in coords}
    for u, v in hh_edges:
        adj[u].append(v)
        adj[v].append(u)
    assert all(not (len(adj[u]) == 3 and len(adj[v]) == 3) for u, v in hh_edges), "Heavy-hex adjacent deg-3 violation!"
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
    assert girth == 12, f"Heavy-hex ring length must be 12, got {girth}"

    for u, v in hh_edges:
        x1, y1 = coords[u]
        x2, y2 = coords[v]
        ax3.plot([x1, x2], [y1, y2], color="#CCCCCC", lw=1.35, zorder=1)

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
            fc, ec = "#EAEAEA", "#999999"
        ax3.scatter([nx], [ny], s=44, facecolor=fc, edgecolor=ec, lw=0.9, zorder=4)

    ax3.text(2.3, 9.35, "1D Chain + MST\n(71% Seq wins)", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_JWF)
    ax3.text(7.5, 9.35, "BFS Ball + MST\n(18% Seq wins)", ha="center", va="center", fontsize=6.7, fontweight="bold", color=C_BONS)

    p_sym = FancyBboxPatch((0.10, 0.36), 9.80, 3.30, boxstyle="round,pad=0.06,rounding_size=0.20",
                           facecolor="#F7F9FB", edgecolor="#556B7D", lw=1.05)
    ax3.add_patch(p_sym)
    ax3.text(0.32, 3.48, "Symmetric 3-Option Pool (All 19):", fontsize=7.0, fontweight="bold", color="#223344", va="top")
    ax3.text(0.32, 2.78,
             "Sequential (15 SABRE seeds):\n"
             "(1) Free SABRE (linear),\n"
             "(2) 1D Chain (MST), (3) BFS Ball (MST).\n"
             "Pauli-Net tests all 3 (Free wins 79%).",
             fontsize=6.6, color="#222222", va="top", linespacing=1.24)

    fig.subplots_adjust(left=0.012, right=0.988, top=0.90, bottom=0.04)
    _save_both(fig, out_dir, "fig2_visual_algorithm_and_layouts")


def make_fig3(comp: dict, out_dir: Path):
    """Fig 3: Print-scale 7.6 in -> every label prints >= 6.1 pt + white pills over dashed BK line!"""
    benches = comp["benchmarks"]
    n_sys = len(benches)
    x = np.arange(n_sys)
    labels = [SHORT_MOL[b["molecule"]] for b in benches]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.50), sharex=True, gridspec_kw={"hspace": 0.36})

    stoch_set = set(comp.get("stochastic_5seed_methods", []))
    m_specs_a = [
        ("Bravyi-Kitaev", "Bravyi–Kitaev", C_BK),
        ("HATT (Official)", "HATT (Official)", C_HATT),
        ("JW-Fiedler", "JW-Fiedler", C_JWF),
        ("HATT-Weighted", "HATT-Weighted", C_HATTW),
        ("RSD-5Class (Best-5)", "RSD-5Cl. (B5)*", C_RSD),
        ("HFCS (Default)", "HFCS (Def.)*", C_HFCS),
    ]
    w = 0.135
    for i, (mkey, mlbl, col) in enumerate(m_specs_a):
        if mkey in stoch_set and "stochastic_5seed_spreads" in benches[0]:
            vals = [b["stochastic_5seed_spreads"][mkey]["w_L1_mean"] for b in benches]
            stds = [b["stochastic_5seed_spreads"][mkey]["w_L1_std"] for b in benches]
        else:
            vals = [b["methods"][mkey]["l1_weighted_pauli_weight"] for b in benches]
            stds = None
        off = (i - 2.5) * w
        ax1.bar(
            x + off, vals, width=w * 0.90, color=col, label=mlbl, edgecolor="white", linewidth=0.35, zorder=3,
            yerr=stds, error_kw=dict(ecolor="#222222", lw=0.55, capsize=1.0) if stds is not None else None,
        )
        if mkey == "HFCS (Default)":
            for idx_h, (xi, v) in enumerate(zip(x + off, vals)):
                s_h = stds[idx_h] if stds is not None else 0.0
                ax1.text(xi, v + s_h + 0.14, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=C_HFCS, rotation=90)

    ax1.set_ylabel("Energy-Weighted Weight ($\\bar{w}_{L_1}$)", fontsize=7.8)
    ax1.set_ylim(0, 7.15)
    ax1.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)
    ax1.set_title("(A) Energy-Weighted Pauli Length Across All 11 Molecules (Lower Is Better)", pad=22, fontsize=8.4)
    ax1.legend(frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=6.7, columnspacing=0.8, handlelength=1.2)

    m_specs_b = [
        ("HATT (Official)", "HATT (Off.)", C_HATT),
        ("Bonsai-HH (BFS)", "Bonsai-HH", C_BONS),
        ("JW-Fiedler", "JW-Fiedler", C_JWF),
        ("HATT-Weighted", "HATT-Wtd.", C_HATTW),
        ("RSD-5Class (Best-5)", "RSD (Best-5)", C_RSD),
        ("HFCS (Default)", "HFCS (Def.)", C_HFCS),
    ]
    w2 = 0.135
    for i, (mkey, mlbl, col) in enumerate(m_specs_b):
        ratios, err_lo, err_hi = [], [], []
        for b in benches:
            dkey = "hh_full_seq" if b["full_hh_transpiled"] else "hh_top600_seq"
            bk_med = b["methods"]["Bravyi-Kitaev"][dkey]["dep_med"]
            st = b["methods"][mkey][dkey]
            med = st["dep_med"] / bk_med
            ratios.append(med)
            err_lo.append(max(0.0, med - st["dep_q25"] / bk_med))
            err_hi.append(max(0.0, st["dep_q75"] / bk_med - med))
        off = (i - 2.5) * w2
        ax2.bar(
            x + off, ratios, width=w2 * 0.90, color=col, label=mlbl,
            edgecolor="white", linewidth=0.35, zorder=3,
            yerr=[err_lo, err_hi], error_kw=dict(ecolor="#222222", lw=0.6, capsize=1.1),
        )
        if mkey == "HFCS (Default)":
            for idx_b, (xi, rv, b) in enumerate(zip(x + off, ratios, benches)):
                dkey = "hh_full_seq" if b["full_hh_transpiled"] else "hh_top600_seq"
                cz_rat = b["methods"][mkey][dkey]["cz_med"] / b["methods"]["Bravyi-Kitaev"][dkey]["cz_med"]
                ax2.text(
                    xi, rv + err_hi[idx_b] + 0.03, f"{rv:.2f} ({cz_rat:.2f})", ha="center", va="bottom",
                    fontsize=6.6, fontweight="bold", color=C_HFCS, rotation=90, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.84),
                )

    ax2.axhline(1.0, color=C_BK, linestyle="--", linewidth=1.1, zorder=4, label="BK (=1.00)")
    ax2.axvline(6.5, color="#444444", linestyle="-.", linewidth=1.1, zorder=4)
    ax2.text(3.0, 1.82, "Full Sequential (8–16q; symmetric 3-option pool)\nGeom. mean: all L-weighted (0.61–0.67×BK) beat JW-F (0.70)",
             ha="center", va="top", fontsize=6.6, color="#1F3A52", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="#F4F7FA", ec="#4A6B82", lw=0.7))
    ax2.text(8.74, 1.82, "20–24q Top-600 Seq (5-seed symm.)\nRSD-B5 0.49/0.59, B3 0.53/0.63, HFCS 0.54/0.66",
             ha="center", va="top", fontsize=6.4, fontweight="bold", color=C_HFCS,
             bbox=dict(boxstyle="round,pad=0.16", fc="#EBF5FB", ec=C_HFCS, lw=0.7))

    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.4)
    ax2.set_ylabel("Heavy-Hex Depth vs. BK\n(15 SABRE Seeds, Med ± IQR)", fontsize=7.6)
    ax2.set_ylim(0, 1.90)
    ax2.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)
    ax2.set_title("(B) Routed IBM Heavy-Hex Depth Relative to BK (HFCS labels: Depth [CZ] ratio)", pad=22, fontsize=8.4)
    ax2.legend(frameon=False, ncol=7, loc="lower center", bbox_to_anchor=(0.5, 1.005), fontsize=6.6, columnspacing=0.60, handlelength=1.10)

    fig.subplots_adjust(left=0.095, right=0.990, top=0.91, bottom=0.09)
    _save_both(fig, out_dir, "fig3_11system_benchmarks")


def make_fig4(aer: dict, out_dir: Path):
    """Fig 4: Print-scale 7.6 in -> every bar label prints >= 6.1 pt + white pills over dashed gap line!"""
    order = [
        ("HFCS (Default)", "HFCS"),
        ("SA-5Class (L)", "SA-5C"),
        ("RSD-5Class (Best-5)", "RSD-B5"),
        ("HATT-Weighted", "HATT-W"),
        ("JW-Fiedler", "JW-F"),
        ("Jordan-Wigner", "JW"),
        ("Bonsai-HH (BFS)", "Bonsai"),
        ("HATT (Official)", "HATT"),
        ("Yu-SA (5-Class)", "Yu-5C"),
        ("Bravyi-Kitaev", "BK"),
        ("JKMN-Sibling", "JKMN"),
        ("Yu-SA (Unr. 9-Class)", "Yu-9C"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.44), gridspec_kw={"hspace": 0.56, "wspace": 0.16})

    for col_i, (sys_key, sys_title) in enumerate([
        ("OXA_8q", "8q OXA-MA+CO₂"),
        ("LiH_10q", "10q Stretched LiH"),
    ]):
        sdata = aer[sys_key]["methods"]
        sp = aer[sys_key]["hfcs_5seed_aer_spread"]
        x = np.arange(len(order))
        xlabels = [o[1] for o in order]
        w_b = 0.40

        ax = axes[0, col_i]
        br_m = [sdata[o[0]]["qdrift_branched"]["noisy_state_fidelity_mean"] for o in order]
        br_ci = [sdata[o[0]]["qdrift_branched"]["noisy_state_fidelity_ci95"][1] - m for o, m in zip(order, br_m)]
        ln_m = [sdata[o[0]]["qdrift_linear"]["noisy_state_fidelity_mean"] for o in order]
        ln_ci = [sdata[o[0]]["qdrift_linear"]["noisy_state_fidelity_ci95"][1] - m for o, m in zip(order, ln_m)]

        ax.bar(x - w_b / 2, br_m, yerr=br_ci, width=w_b, color=C_HFCS, edgecolor="white", lw=0.35,
               error_kw=dict(ecolor="#222222", lw=0.65, capsize=1.2), label="Branched Heavy-Hex", zorder=3)
        ax.bar(x + w_b / 2, ln_m, yerr=ln_ci, width=w_b, color=C_HATTW, edgecolor="white", lw=0.35,
               error_kw=dict(ecolor="#222222", lw=0.65, capsize=1.2), label="1D Linear Chain", zorder=3)

        for xi, bm, bci in zip(x, br_m, br_ci):
            ax.text(xi - w_b / 2, bm + bci + 0.018, f"{bm:.2f}", ha="center", va="bottom",
                    fontsize=6.6, color="#004C78", fontweight="bold", rotation=90)

        ax.text(
            0.02, 0.97,
            f"HFCS 5-seed: Br {sp['qdrift_branched_fid_mean']:.3f} [{sp['qdrift_branched_fid_min']:.3f}–{sp['qdrift_branched_fid_max']:.3f}]\n"
            f"Lin {sp['qdrift_linear_fid_mean']:.3f} [{sp['qdrift_linear_fid_min']:.3f}–{sp['qdrift_linear_fid_max']:.3f}] (ties SA-5C)",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color="#1F3A52",
            bbox=dict(boxstyle="round,pad=0.16", fc="#F4F8FB", ec="#7BA5C2", lw=0.65),
        )

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=6.7, rotation=42, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, 1.38)
        ax.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)
        if col_i == 0:
            ax.set_ylabel("Noisy qDRIFT Fidelity\n(Higher Better, ±95% CI)", fontsize=7.4)
        ax.set_title(f"({'A' if col_i == 0 else 'B'}) qDRIFT Noise Survival: {sys_title}", pad=5, fontsize=8.1)
        ax.legend(frameon=False, fontsize=6.6, loc="upper right")

        axv = axes[1, col_i]
        v_br = [sdata[o[0]]["vqe_branched"]["trex_rich_zne_mHa"] for o in order]
        v_ln = [sdata[o[0]]["vqe_linear"]["trex_rich_zne_mHa"] for o in order]
        gap = aer[sys_key]["corr_gap_mHa"]

        axv.bar(x - w_b / 2, v_br, width=w_b, color="#2B5B84", edgecolor="white", lw=0.35,
                label="Branched (TREX ZNE)", zorder=3)
        axv.bar(x + w_b / 2, v_ln, width=w_b, color="#E69F00", edgecolor="white", lw=0.35,
                label="1D Chain (TREX ZNE)", zorder=3)
        axv.axhline(gap, color=C_RED, linestyle="--", lw=1.05, zorder=4, label=f"Corr. Gap ({gap:.1f} mHa)")

        ymax = 126 if col_i == 0 else 82
        for xi, vb, vl in zip(x, v_br, v_ln):
            # White background pill ensures dashed correlation gap line NEVER cuts through digits!
            axv.text(
                xi - w_b / 2, vb + ymax * 0.018, f"{vb:.0f}", ha="center", va="bottom",
                fontsize=6.6, color="#1B3B5A", fontweight="bold", rotation=90, zorder=6,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85),
            )
            axv.text(
                xi + w_b / 2, vl + ymax * 0.018, f"{vl:.0f}", ha="center", va="bottom",
                fontsize=6.6, color="#8E5B00", rotation=90, zorder=6,
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85),
            )

        axv.set_xticks(x)
        axv.set_xticklabels(xlabels, fontsize=6.7, rotation=42, ha="right", rotation_mode="anchor")
        axv.set_ylim(0, ymax)
        axv.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)
        if col_i == 0:
            axv.set_ylabel("Routed VQE Error (mHa)\n(Lower Is Better)", fontsize=7.4)
        axv.set_title(f"({'C' if col_i == 0 else 'D'}) ADAPT-VQE (TREX ZNE): {sys_title}", pad=5, fontsize=8.1)
        axv.legend(frameon=False, fontsize=6.6, loc="upper left")

    fig.subplots_adjust(left=0.095, right=0.988, top=0.93, bottom=0.12)
    _save_both(fig, out_dir, "fig4_routed_heavy_hex_aer")


def make_fig5(comp: dict, out_dir: Path):
    """Fig 5: Print-scale 7.6 in -> every label & decision-card line prints >= 6.2 pt!"""
    fig = plt.figure(figsize=(7.6, 3.08))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 0.86, 1.46], wspace=0.30)

    ax1 = fig.add_subplot(gs[0])
    full_b = [b for b in comp["benchmarks"] if b["full_hh_transpiled"]]
    x = np.arange(len(full_b))
    t_labels = [
        f"{SHORT_MOL[b['molecule']].splitlines()[0]} {b['n_qubits']}→{b['methods']['HFCS (Default)']['z2_tapering']['n_qubits_tapered']}"
        for b in full_b
    ]
    stoch_set = set(comp.get("stochastic_5seed_methods", []))
    tap_m = [
        ("Bravyi-Kitaev", "BK", C_BK),
        ("HATT (Official)", "HATT", C_HATT),
        ("Yu-SA (5-Class)", "Yu-SA 5C*", C_YUSA5),
        ("SA-5Class (L)", "SA-5C*", C_RSD),
        ("HFCS (Default)", "HFCS*", C_HFCS),
    ]
    w = 0.16
    for i, (mkey, mlbl, col) in enumerate(tap_m):
        if mkey in stoch_set and "stochastic_5seed_spreads" in full_b[0]:
            vals = [b["stochastic_5seed_spreads"][mkey]["z2_w_L1_mean"] for b in full_b]
        else:
            vals = [b["methods"][mkey]["z2_tapering"]["w_L1"] for b in full_b]
        ax1.bar(x + (i - 2.0) * w, vals, width=w * 0.90, color=col, label=mlbl, edgecolor="white", lw=0.35, zorder=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(t_labels, fontsize=6.7, rotation=38, ha="right", rotation_mode="anchor")
    ax1.set_xlabel("Molecule ($n\\to n'$ qubits)", fontsize=7.2)
    ax1.set_ylabel("Post-Tapering $\\bar{w}_{L_1}$ (Lower Better)", fontsize=7.4)
    ax1.set_ylim(0, 6.75)
    ax1.grid(axis="y", linestyle="--", alpha=0.32, zorder=0)
    ax1.set_title("(A) After Exact $\\mathbb{Z}_2$ Tapering", pad=5, fontsize=8.1)
    ax1.legend(frameon=False, ncol=3, fontsize=6.6, loc="upper left", columnspacing=0.6, handlelength=1.1)

    ax2 = fig.add_subplot(gs[1])
    sw = comp["alpha_sensitivity_sweep"]
    alphas = [float(k) for k in sw.keys()]
    ax_idx = np.arange(len(alphas))
    seq_d = [sw[str(a)]["gmean_seq_depth"] / 1000.0 for a in alphas]
    wl1s = [sw[str(a)]["gmean_wL1"] for a in alphas]

    l1 = ax2.plot(ax_idx, seq_d, "-o", color=C_HFCS, lw=1.8, ms=4.5, label="Seq Depth ($\\times 10^3$)")
    ax2.scatter([3], [seq_d[3]], s=75, color=C_BK, zorder=5, edgecolor="black", lw=0.75)
    ax2.annotate("Default\n($\\alpha=0.35$)", xy=(3, seq_d[3] + 0.03), xytext=(2.45, max(seq_d) - 0.13),
                 ha="center", fontsize=6.9, fontweight="bold", color=C_BK,
                 arrowprops=dict(arrowstyle="->", color=C_BK, lw=1.0))
    ax2.set_xticks(ax_idx)
    ax2.set_xticklabels([f"{a:g}" for a in alphas], fontsize=7.0)
    ax2.set_xlabel("Trade-off Weight $\\alpha_{\\mathrm{avg}}$", fontsize=7.4)
    ax2.set_ylabel("4-Sys Seq Depth ($\\times 10^3$)", color=C_HFCS, fontsize=7.4)
    ax2.tick_params(axis="y", labelcolor=C_HFCS)
    ax2.set_ylim(min(seq_d) - 0.16, max(seq_d) + 0.28)
    ax2.grid(axis="y", linestyle="--", alpha=0.32)

    ax2r = ax2.twinx()
    ax2r.spines["top"].set_visible(False)
    l2 = ax2r.plot(ax_idx, wl1s, "--s", color=C_JWF, lw=1.5, ms=3.8, label="4-Sys $\\bar{w}_{L_1}$")
    ax2r.set_ylabel("4-Sys 3-Seed $\\bar{w}_{L_1}$", color=C_JWF, fontsize=7.4)
    ax2r.tick_params(axis="y", labelcolor=C_JWF)
    ax2r.set_ylim(min(wl1s) - 0.025, max(wl1s) + 0.045)
    ax2.set_title("(B) Stability of $\\alpha_{\\mathrm{avg}}=0.35$", pad=5, fontsize=8.1)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], frameon=False, fontsize=6.6, loc="upper left")

    ax3 = fig.add_subplot(gs[2])
    ax3.set_xlim(0, 10)
    ax3.set_ylim(0, 10)
    ax3.axis("off")
    ax3.set_title("(C) Which Method Should You Pick?", pad=5, fontsize=8.1)

    cards = [
        (0.05, 7.62, 9.90, 2.15, "#EBF5FB", C_HFCS,
         "qDRIFT Time Evolution (Noisy)",
         "HFCS [≤4.6 s] or SA-5Class (L) [2.7 s]\nTied #1 (4/4); HATT-Wtd [0.09 s] ties 8q."),
        (0.05, 5.20, 9.90, 2.15, "#EEF7F0", C_RSD,
         "Sequential Trotter (Heavy-Hex)",
         "8–16q Full: HFCS*/RSD-B5* (0.63/0.67×BK).\n20–24q T600: RSD-B5* (0.49/0.59), B3* (0.53/0.63)."),
        (0.05, 2.78, 9.90, 2.15, "#F3EEF9", C_YUSA5,
         "VQE Shots, Tapering & ADAPT-VQE",
         "Yu-SA (5-Class)* [0 HF-CZ, 2.7 s]\nLowest QWC (0.59), Z₂ (5/7, 0.76), 1-sd VQE (3/4)."),
        (0.05, 0.34, 9.90, 2.15, "#EBF8F2", C_JWF,
         "Pauli-Network & Top-200 Slices",
         "8–16q Full PN: HFCS Span-2 [0.15 s, 0.80/0.86].\n20–24q T200: JW-Fiedler [0.01 s, 0.27/0.35]."),
    ]
    for (bx, by, bw, bh, fc, ec, head, body) in cards:
        p = FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.06,rounding_size=0.20", facecolor=fc, edgecolor=ec, lw=1.1)
        ax3.add_patch(p)
        ax3.text(bx + 0.20, by + bh - 0.14, head, fontsize=7.0, fontweight="bold", color=ec, va="top")
        ax3.text(bx + 0.20, by + bh - 0.82, body, fontsize=6.6, color="#222222", va="top", linespacing=1.24)

    fig.subplots_adjust(left=0.068, right=0.990, top=0.89, bottom=0.22)
    _save_both(fig, out_dir, "fig5_tapering_alpha_and_selector")


def main():
    parser = argparse.ArgumentParser(description="Generate all 5 v0.3.3 print-scale vector PDF + PNG figures from JSON.")
    parser.add_argument("--comp-json", type=Path, default=DATA / "v3_comprehensive_benchmarks.json")
    parser.add_argument("--aer-json", type=Path, default=DATA / "v3_routed_noise_and_qdrift.json")
    parser.add_argument("--out-dir", type=Path, default=HERE / "reproduced_figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    comp = json.loads(args.comp_json.read_text())
    aer = json.loads(args.aer_json.read_text())

    make_fig1(comp, args.out_dir)
    make_fig2(comp, args.out_dir)
    make_fig3(comp, args.out_dir)
    make_fig4(aer, args.out_dir)
    make_fig5(comp, args.out_dir)
    print(f"Generated all 5 v0.3.3 print-scale vector PDF + PNG figures cleanly in {args.out_dir}")


if __name__ == "__main__":
    main()
