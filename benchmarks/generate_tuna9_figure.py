#!/usr/bin/env python3
"""
Generate Publication Figure 6: Live Superconducting Hardware Validation on QuTech Tuna-9.

Reads archived JSON from ha_att_cs_pkg/benchmarks/data/v3_tuna9_live_hardware.json and produces
a 3-panel vector PDF + 300 DPI PNG matching the Okabe-Ito typography and layout of Figs. 1-5:
  (a) QuTech Tuna-9 physical 9-qubit transmon layout showing the 8 healthy qubits
      {Q0, Q1, Q2, Q3, Q4, Q5, Q6, Q8} with 9 active CZ couplers and the excluded TLS qubit Q7,
      annotated with live pre/post readout fidelities.
  (b) Interleaved 8-qubit OXA-MA+CO2 qDRIFT mirror-circuit survival probability across all 5
      0-CZ encodings (showing both raw measured P_raw and readout-normalized P_norm with
      mean +/- SE and individual paired trajectory points).
  (c) Routed mirror CZ count vs. measured survival probability across all 60 live hardware
      executions (12 trajectories x 5 encodings), showing empirical exponential decay fit
      P_norm ~ (1 - eps_CZ)^CZ_mirror.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 8.2,
    "axes.titlesize": 8.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Exact Okabe-Ito palette matching Figs. 1-5
COLORS = {
    "HFCS (Default)": "#0072B2",
    "HATT-Weighted": "#00B4D8",
    "JW-Fiedler": "#009E73",
    "HATT (Official)": "#E69F00",
    "Bravyi-Kitaev": "#D55E00",
}
SHORT_LABELS = {
    "HFCS (Default)": "HFCS\n(Default)",
    "HATT-Weighted": "HATT-\nWeighted",
    "JW-Fiedler": "JW-\nFiedler",
    "HATT (Official)": "HATT\n(Official)",
    "Bravyi-Kitaev": "Bravyi-\nKitaev",
}
SHORT_ONE = {
    "HFCS (Default)": "HFCS",
    "HATT-Weighted": "HATT-W",
    "JW-Fiedler": "JW-F",
    "HATT (Official)": "HATT",
    "Bravyi-Kitaev": "BK",
}


def make_figure(data_path: Path, out_dirs: list[Path], stem: str = "fig6_tuna9_live_hardware"):
    doc = json.loads(data_path.read_text())
    methods = doc["methods"]
    summary = doc["summary"]
    ro = doc["readout_calibration_average"]
    trajs = doc["trajectories"]
    paired = doc["paired_tests_hfcs_vs"]

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25), gridspec_kw={"width_ratios": [1.02, 1.28, 1.15]})
    fig.subplots_adjust(left=0.04, right=0.985, top=0.86, bottom=0.19, wspace=0.28)

    # ------------------------------------------------------------------
    # Panel (a): QuTech Tuna-9 9-qubit superconducting topology (Q7 excluded)
    # ------------------------------------------------------------------
    ax = axes[0]
    ax.set_title("(a) QuTech Tuna-9 healthy 8q subgraph", pad=8)
    # Clean diamond-lattice physical coordinates matching Tuna-9 coupling graph:
    # Edges: (0,1),(0,2),(1,3),(1,4),(2,4),(2,5),(3,6),(4,6),(6,8) + TLS edges (4,7),(5,7),(7,8)
    pos = {
        0: (1.5, 3.0),
        1: (0.7, 2.15),
        2: (2.3, 2.15),
        3: (0.15, 1.2),
        4: (1.5, 1.2),
        5: (2.85, 1.2),
        6: (0.85, 0.25),
        7: (2.15, 0.25),
        8: (1.5, -0.55),
    }
    healthy_edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 4), (2, 5), (3, 6), (4, 6), (6, 8)]
    tls_edges = [(4, 7), (5, 7), (7, 8)]

    for u, v in tls_edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        ax.plot([x1, x2], [y1, y2], color="#C0392B", lw=1.2, ls="--", alpha=0.55, zorder=1)
    for u, v in healthy_edges:
        x1, y1 = pos[u]
        x2, y2 = pos[v]
        ax.plot([x1, x2], [y1, y2], color="#2C3E50", lw=2.0, alpha=0.85, zorder=2)

    ro_map = {pq: 0.5 * (ro["f0_given_0"][i] + ro["f1_given_1"][i]) for i, pq in enumerate(ro["physical_qubits"])}
    for q, (x, y) in pos.items():
        if q == 7:
            c = Circle((x, y), 0.30, facecolor="#FADBD8", edgecolor="#C0392B", lw=1.6, ls="--", zorder=3)
            ax.add_patch(c)
            ax.text(x, y + 0.07, f"Q{q}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#922B21", zorder=4)
            ax.text(x, y - 0.12, "TLS", ha="center", va="center", fontsize=5.8, fontweight="bold", color="#922B21", zorder=4)
        else:
            c = Circle((x, y), 0.30, facecolor="#EBF5FB", edgecolor="#0072B2", lw=1.5, zorder=3)
            ax.add_patch(c)
            ax.text(x, y + 0.07, f"Q{q}", ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1B4F72", zorder=4)
            ax.text(x, y - 0.12, f"{100*ro_map[q]:.0f}%", ha="center", va="center", fontsize=5.7, color="#2C3E50", zorder=4)

    # Compact status note inside panel (a)
    ax.text(
        1.5, -1.08,
        f"Pre/post cal: mean $F_0$={100*ro['mean_f0']:.1f}%, $F_1$={100*ro['mean_f1']:.1f}%\n"
        f"{doc['n_trajectories']} interleaved 5-circuit batches ({doc['shots_per_circuit']:,} shots/ckt)",
        ha="center", va="top", fontsize=6.5, color="#34495E",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8F9F9", edgecolor="#D5D8DC", lw=0.7),
    )
    ax.set_xlim(-0.38, 3.38)
    ax.set_ylim(-1.62, 3.48)
    ax.set_aspect("equal")
    ax.axis("off")

    # ------------------------------------------------------------------
    # Panel (b): Live Tuna-9 raw & readout-normalized survival across 5 encodings
    # ------------------------------------------------------------------
    ax = axes[1]
    ax.set_title("(b) Live OXA-MA+CO₂ 8q mirror survival", pad=8)
    x = np.arange(len(methods))
    w = 0.35

    raw_means = [summary[m]["p_raw_mean"] for m in methods]
    raw_ses = [summary[m]["p_raw_se"] for m in methods]
    norm_means = [summary[m]["p_norm_mean"] for m in methods]
    norm_ses = [summary[m]["p_norm_se"] for m in methods]
    cols = [COLORS[m] for m in methods]

    ax.bar(
        x - w / 2, raw_means, width=w, color=cols, alpha=0.92, edgecolor="#1B2631", lw=0.6,
        yerr=raw_ses, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#1B2631"}, label="Raw $P_{\\mathrm{raw}}$", zorder=3,
    )
    ax.bar(
        x + w / 2, norm_means, width=w, color=cols, alpha=0.40, edgecolor=cols, lw=1.0, hatch="///",
        yerr=norm_ses, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#1B2631"}, label="RO-norm $P_{\\mathrm{norm}}$", zorder=3,
    )

    # Value labels above bars (clean headroom)
    for idx_m in range(len(methods)):
        ax.text(idx_m - w / 2, raw_means[idx_m] + raw_ses[idx_m] + 0.010, f"{raw_means[idx_m]:.3f}",
                ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#1B2631")
        ax.text(idx_m + w / 2, norm_means[idx_m] + norm_ses[idx_m] + 0.010, f"{norm_means[idx_m]:.3f}",
                ha="center", va="bottom", fontsize=5.9, color="#34495E")

    # Clean significance bracket: HFCS vs Bravyi-Kitaev (RO-norm Holm-adjusted paired t)
    p_holm_bk = doc["holm_bonferroni_m4"]["readout_normalized"]["Bravyi-Kitaev"]["p_paired_t_holm4"]
    ratio_bk = norm_means[0] / norm_means[4]
    y_brk = 0.325
    ax.plot([0 + w / 2, 0 + w / 2, 4 + w / 2, 4 + w / 2], [y_brk - 0.012, y_brk, y_brk, y_brk - 0.012],
            color="#2C3E50", lw=0.9, zorder=5)
    ax.text(2.0 + w / 2, y_brk + 0.006,
            f"HFCS vs. BK: {ratio_bk:.2f}$\\times$ ($p_{{\\mathrm{{Holm}}}}={p_holm_bk:.3f}$)",
            ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#1B4F72")

    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABELS[m] for m in methods], fontsize=7.0)
    ax.set_ylabel("Mirror-circuit survival (mean $\\pm$ SE)")
    ax.set_ylim(0.0, 0.425)
    ax.grid(axis="y", ls=":", alpha=0.45, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D5D8DC", loc="upper right", fontsize=6.5)

    # ------------------------------------------------------------------
    # Panel (c): Routed mirror CZ vs. measured survival (all 60 live circuits)
    # ------------------------------------------------------------------
    ax = axes[2]
    ax.set_title("(c) Routed CZ vs. live survival (60 circuits)", pad=8)
    all_cz, all_pnorm = [], []
    for m in methods:
        czs = [r["mirror_cz"] for tr in trajs for r in tr["records"] if r["method"] == m]
        pns = [r["p_norm"] for tr in trajs for r in tr["records"] if r["method"] == m]
        all_cz.extend(czs)
        all_pnorm.extend(pns)
        ax.scatter(
            czs, pns, s=26, color=COLORS[m], alpha=0.82, edgecolors="#1B2631", linewidths=0.45,
            label=f"{SHORT_ONE[m]} ({summary[m]['mirror_cz_mean']:.1f} CZ)", zorder=4,
        )
        # Plot encoding centroid star
        ax.scatter(
            [summary[m]["mirror_cz_mean"]], [summary[m]["p_norm_mean"]],
            s=88, marker="*", color=COLORS[m], edgecolors="#111111", linewidths=0.75, zorder=6,
        )

    # Empirical log-linear fit across ALL n=60 circuits (exact match to doc["decay_fit"])
    cz_arr = np.array(all_cz, dtype=float)
    pn_arr = np.array(all_pnorm, dtype=float)
    slope, intercept = np.polyfit(cz_arr, np.log(pn_arr), 1)
    dfit = doc["decay_fit"]
    xs = np.linspace(max(10.0, cz_arr.min() - 3), cz_arr.max() + 3, 120)
    ys = np.exp(intercept + slope * xs)
    ax.plot(xs, ys, color="#2C3E50", ls="--", lw=1.35, zorder=3)
    ax.text(
        0.97, 0.96,
        f"Log-linear fit ($n={dfit['n_circuits']}$):\n"
        f"$\\epsilon_{{\\mathrm{{eff}}}}={100*dfit['eff_error_per_cz']:.2f}\\%$/CZ, $r={dfit['pearson_r_cz_vs_log_pnorm']:.2f}$",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color="#1B2631",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9F9", edgecolor="#D5D8DC", lw=0.7),
    )

    ax.set_xlabel("Routed mirror CZ gate count ($2\\times$ forward)")
    ax.set_ylabel("RO-normalized survival $P_{\\mathrm{norm}}$")
    ax.set_ylim(0.0, 0.69)
    ax.grid(True, ls=":", alpha=0.45, zorder=0)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D5D8DC", loc="upper right",
              bbox_to_anchor=(0.985, 0.77), fontsize=6.4, ncol=1)

    for od in out_dirs:
        od.mkdir(parents=True, exist_ok=True)
        fig.savefig(od / f"{stem}.pdf")
        fig.savefig(od / f"{stem}.png", dpi=300)
    plt.close(fig)
    print(f"Saved {stem}.pdf/.png to {[str(d) for d in out_dirs]}")


def main():
    parser = argparse.ArgumentParser(description="Generate Figure 6 from archived Tuna-9 live hardware JSON.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "v3_tuna9_live_hardware.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "reproduced_tuna9_figures",
    )
    args = parser.parse_args()
    make_figure(args.data, [args.out_dir])


if __name__ == "__main__":
    main()
