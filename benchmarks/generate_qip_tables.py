#!/usr/bin/env python3
"""
Programmatically generate all 6 Springer Quantum Information Processing (QIP) tables
directly from archived JSONs (schema v3.4), including:
  - Table 1: 11 molecular active spaces (drawn from 5 chemical systems)
  - Table 2: 19-row symmetric algebraic & logical ratios vs. Bravyi-Kitaev
  - Table 3: Symmetric IBM heavy-hex routing + external Quantinuum TKET PauliSimp
  - Table 4: Exact Z2 qubit tapering & 3-seed alpha_avg sensitivity
  - Table 5: Symmetric 5-seed IBM Heron r2 routed qDRIFT fidelity
  - Table 6: Symmetric 5-seed IBM Heron r2 routed Qubit-ADAPT-VQE energy errors

Writes to ``reproduced_qip_tables/`` by default so manuscript files in ``tables/``
are never overwritten unless ``--out-dir`` is explicitly passed.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" if (HERE / "data").exists() else HERE.parent / "ha_att_cs_pkg" / "benchmarks" / "data"


def fmt_int(v: int) -> str:
    return f"{v:,}".replace(",", "{,}")


def generate_qip_tables(comp_path: Path, aer_path: Path, tket_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = json.loads(comp_path.read_text())
    aer = json.loads(aer_path.read_text())
    tket = json.loads(tket_path.read_text())
    benches = comp["benchmarks"]
    full_b = [b for b in benches if b["full_hh_transpiled"]]
    big_b = [b for b in benches if not b["full_hh_transpiled"]]
    stoch_set = set(comp.get("stochastic_5seed_methods", []))
    aer_stoch = set(aer["OXA_8q"]["stochastic_5seed_aer_spreads"].keys())
    tket_gm = tket["geom_mean_vs_bk"]

    # =====================================================================
    # TABLE 1: 11 Molecular Active Spaces Drawn from 5 Chemical Systems
    # =====================================================================
    MOL_META = {
        "OXA-MA+CO2_8q": (r"OXA-MA+CO$_2$ (8q)", r"MMFF94s$^\dagger$", r"STO-3G"),
        "LiH_10q": (r"LiH (10q)", r"$R{=}2.50\;\text{\AA}$", r"6-31G"),
        "H2O_12q": (r"H$_2$O (12q)", r"$1.80\;\text{\AA},\;104.5^\circ$", r"6-31G"),
        "N2_12q": (r"N$_2$ (12q)", r"$R{=}2.00\;\text{\AA}$", r"STO-3G"),
        "CO2_12q": (r"CO$_2$ (12q)", r"$1.28\;\text{\AA},\;135^\circ$", r"6-31G"),
        "OXA-MA+CO2_12q": (r"OXA-MA+CO$_2$ (12q)", r"MMFF94s$^\dagger$", r"STO-3G"),
        "H2O_16q": (r"H$_2$O (16q)", r"$1.80\;\text{\AA},\;104.5^\circ$", r"6-31G*"),
        "N2_20q": (r"N$_2$ (20q)", r"$R{=}2.00\;\text{\AA}$", r"6-31G"),
        "OXA-MA+CO2_20q": (r"OXA-MA+CO$_2$ (20q)", r"MMFF94s$^\dagger$", r"STO-3G"),
        "H2O_24q": (r"H$_2$O (24q)", r"$1.80\;\text{\AA},\;104.5^\circ$", r"6-31G*"),
        "N2_24q": (r"N$_2$ (24q)", r"$R{=}2.00\;\text{\AA}$", r"6-31G"),
    }

    t1 = [
        r"\begin{table}[t]",
        r"\caption{Eleven molecular active spaces drawn from five chemical systems (PySCF~2.15.0 MP2 natural orbitals, interleaved spin-orbital order). $^\dagger$Constrained MMFF94s nucleophilic-approach geometry ($r_{\mathrm{NC}}=1.95\;\text{\AA}$, $\angle_{\mathrm{OCO}}=138^\circ$; the \texttt{ts} tag in \texttt{oxa\_ma\_co2\_ts.xyz} is a label for this constrained geometry, not a DFT-optimized transition state). Diag.\ $L_1$ is the pure-$Z$ share of Jordan--Wigner $L_1$ weight.}\label{tab:molecules}",
        r"\centering",
        r"\fontsize{7.2}{8.6}\selectfont",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lllcccccl@{}}",
        r"\toprule",
        r"Active space & Geometry & Basis & CAS & $n$ & $M$ & Diag.\ $L_1$ & Tol. & Scope \\",
        r"\midrule",
    ]
    for b in benches:
        m_lbl, geom, bas = MOL_META[b["molecule"]]
        cas = f"({b['nelecas']}e,{b['ncas']}o)"
        scope = "Full" if b["full_hh_transpiled"] else "T600/200"
        exp_tol = int(round(math.log10(b["tol"])))
        tol_s = f"$10^{{{exp_tol}}}$" if b["tol"] in (1e-6, 1e-5) else r"$5{\times}10^{-5}$"
        t1.append(
            f"{m_lbl} & {geom} & {bas} & {cas} & {b['n_qubits']} & {fmt_int(b['n_pauli_terms'])} & "
            f"{b['jw_diagonal_l1_fraction']*100:.1f}\\% & {tol_s} & {scope} \\\\"
        )
    t1 += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (out_dir / "table1_molecules.tex").write_text("\n".join(t1) + "\n")

    # =====================================================================
    # TABLE 2 (Algebraic) & TABLE 3 (Heavy-Hex + External TKET)
    # =====================================================================
    def val_t2(b, k, col):
        if k in stoch_set and "stochastic_5seed_spreads" in b and col not in ("t2d", "t2c"):
            sp = b["stochastic_5seed_spreads"][k]
            return {
                "wl1": sp["w_L1_mean"], "wavg": sp["w_avg_mean"], "L": sp["L_mean"],
                "qwc": sp["qwc_mean"], "pnc": sp["pn_cnot_mean"],
                "fsd": sp["hh_seq_dep_mean"], "fsc": sp["hh_seq_cz_mean"],
                "fpd": sp["hh_pn_dep_mean"], "fpc": sp["hh_pn_cz_mean"],
                "tsd": sp["hh_seq_dep_mean"], "tsc": sp["hh_seq_cz_mean"],
                "tpd": sp["hh_pn_dep_mean"], "tpc": sp["hh_pn_cz_mean"],
            }[col]
        m = b["methods"][k]
        return {
            "wl1": m["l1_weighted_pauli_weight"], "wavg": m["avg_pauli_weight"], "L": m["objective_L"],
            "qwc": m["qwc_measurement_groups"], "pnc": m["pauli_network_cnots"],
            "fsd": m["hh_full_seq"]["dep_med"] if b["full_hh_transpiled"] else None,
            "fsc": m["hh_full_seq"]["cz_med"] if b["full_hh_transpiled"] else None,
            "fpd": m["hh_full_pn"]["dep_med"] if b["full_hh_transpiled"] else None,
            "fpc": m["hh_full_pn"]["cz_med"] if b["full_hh_transpiled"] else None,
            "tsd": m["hh_top600_seq"]["dep_med"] if not b["full_hh_transpiled"] else None,
            "tsc": m["hh_top600_seq"]["cz_med"] if not b["full_hh_transpiled"] else None,
            "tpd": m["hh_top600_pn"]["dep_med"] if not b["full_hh_transpiled"] else None,
            "tpc": m["hh_top600_pn"]["cz_med"] if not b["full_hh_transpiled"] else None,
            "t2d": m["hh_top200_seq"]["dep_med"] if not b["full_hh_transpiled"] else None,
            "t2c": m["hh_top200_seq"]["cz_med"] if not b["full_hh_transpiled"] else None,
        }[col]

    def gm_t2(k, col, sub):
        return float(np.exp(np.mean([math.log(val_t2(b, k, col) / val_t2(b, "Bravyi-Kitaev", col)) for b in sub])))

    METHOD_DISPLAY = [
        ("Jordan-Wigner", r"Jordan--Wigner"),
        ("JW-Fiedler", r"JW-Fiedler (1D)"),
        ("Bravyi-Kitaev", r"Bravyi--Kitaev (ref.)"),
        ("JKMN-Balanced", r"JKMN-Bal.~\cite{jiang2020}"),
        ("JKMN-Sibling", r"JKMN-Sibling"),
        ("Bonsai-HH (BFS)", r"Bonsai-HH$^{\mathrm{r}}$~\cite{miller2023bonsai}"),
        ("HATT (Official)", r"HATT (Off.)~\cite{liu2025hatt}"),
        ("Yu-SA (Unr. 9-Class)", r"Yu-SA (9C)$^{\ast,\mathrm{r}}$~\cite{yu2025clifford}"),
        ("Yu-SA (5-Class)", r"Yu-SA (5C)$^{\ast,\mathrm{r}}$"),
        ("HATT-Weighted", r"HATT-Weighted"),
        ("SA-5Class (L)", r"SA-5C ($\mathcal{L}$)$^{\ast,\mathrm{r}}$"),
        ("RSD-5Class (Med-5)", r"pRSD-5C (Med-5$^\dagger$)$^{\mathrm{r}}$~\cite{yang2026rsd}"),
        ("RSD-5Class (Best-3)", r"pRSD-5C (B3)$^{\ast,\mathrm{r}}$~\cite{yang2026rsd}"),
        ("RSD-5Class (Best-5)", r"pRSD-5C (B5)$^{\ast,\mathrm{r}}$~\cite{yang2026rsd}"),
        ("HFCS (Greedy-Only)", r"HFCS (Greedy)"),
        ("HFCS (No-S_CNOT)", r"HFCS (No-S)$^\ast$"),
        ("HFCS (Span-2 Local)", r"HFCS (Span-2)"),
        ("HFCS (Default)", r"\textbf{HFCS (Def.)}$^\ast$"),
        ("HFCS (Unr. 9-Class)", r"HFCS (Unr., 1s)"),
    ]

    core_keys = [k for k, _ in METHOD_DISPLAY[:18]]
    mc_map = {}
    for k, _ in METHOD_DISPLAY:
        if k in stoch_set and "stochastic_5seed_spreads" in benches[0]:
            hmin = min(b["stochastic_5seed_spreads"][k]["hf_prep_cz_min"] for b in benches)
            hmax = max(b["stochastic_5seed_spreads"][k]["hf_prep_cz_max"] for b in benches)
        else:
            hfs = [b["methods"][k]["hf_prep_cz"] for b in benches]
            hmin, hmax = min(hfs), max(hfs)
        tk_r = tket_gm.get(k)
        mc_map[k] = {
            "wl1": gm_t2(k, "wl1", benches), "wavg": gm_t2(k, "wavg", benches), "L": gm_t2(k, "L", benches),
            "qwc": gm_t2(k, "qwc", benches), "pnc": gm_t2(k, "pnc", benches),
            "fsd": gm_t2(k, "fsd", full_b), "fsc": gm_t2(k, "fsc", full_b),
            "fpd": gm_t2(k, "fpd", full_b), "fpc": gm_t2(k, "fpc", full_b),
            "tkd": tk_r["dep_ratio"] if tk_r else None, "tkc": tk_r["cz_ratio"] if tk_r else None,
            "tsd": gm_t2(k, "tsd", big_b), "tsc": gm_t2(k, "tsc", big_b),
            "tpd": gm_t2(k, "tpd", big_b), "tpc": gm_t2(k, "tpc", big_b),
            "t2d": gm_t2(k, "t2d", big_b), "t2c": gm_t2(k, "t2c", big_b),
            "hf": f"{hmin}--{hmax}" if hmin != hmax else f"{hmin}",
            "t": max(b["methods"][k]["opt_time_sec"] for b in benches),
        }

    mins = {c: min(mc_map[k][c] for k in core_keys if mc_map[k][c] is not None)
            for c in ["wl1", "wavg", "L", "qwc", "pnc", "fsd", "fsc", "fpd", "fpc", "tkd", "tkc", "tsd", "tsc", "tpd", "tpc", "t2d", "t2c"]}

    def bf(v, c, is_u=False, dec=3):
        s = f"{v:.{dec}f}"
        tol = 5e-3 if dec == 2 else 5e-4
        return rf"\textbf{{{s}}}" if (not is_u and abs(round(v, dec) - round(mins[c], dec)) < tol / 5.0) else s

    t2 = [
        r"\begin{table}[t]",
        r"\caption{Algebraic and logical geometric-mean ratios relative to Bravyi--Kitaev (1.000; lower is better) across all 11 active spaces (8--24q). Markers: $^\ast$symmetric 5-seed mean (\texttt{42..442}); $^{\mathrm{r}}$in-package re-implementation (\texttt{pRSD-5C}: 2-qubit randomized pair descent in the 5-class subgroup, inspired by multi-qubit RSD~\cite{yang2026rsd}); $^\dagger$1-run time ($5$ runs total $7.21\;\mathrm{s}$); \texttt{1s} single base seed (\texttt{42}). HF-CZ reports min--max across all evaluated seeds and 11 active spaces (e.g., \texttt{Yu-SA 9C}$^\ast$ reaches 13 \texttt{HF-CZ} on \texttt{N2\_12q} across the five-seed sweep, max 4 on \texttt{seed=42}). Max $t$ gives same-session \texttt{seed=42} 24q runtime (5-seed \texttt{HFCS} max $4.64\;\mathrm{s}$ plus $0.011\;\mathrm{s}$ verification). Bold marks the lowest value among the 18 constrained/external rows (excluding the single-seed unconstrained \texttt{HFCS} ablation at the bottom).}\label{tab:algebraic}",
        r"\centering",
        r"\fontsize{7.2}{8.6}\selectfont",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lccccccc@{}}",
        r"\toprule",
        r"Method & $\bar{w}_{L_1}$ & $\bar{w}_{\mathrm{avg}}$ & $\mathcal{L}$ & QWC & PN-CN & HF-CZ & Max $t$ (s) \\",
        r"\midrule",
    ]
    for idx, (k, disp) in enumerate(METHOD_DISPLAY):
        if idx in (9, 14, 18):
            t2.append(r"\midrule")
        m = mc_map[k]
        u = (k == "HFCS (Unr. 9-Class)")
        t2.append(
            f"{disp} & {bf(m['wl1'], 'wl1', u)} & {bf(m['wavg'], 'wavg', u)} & {bf(m['L'], 'L', u)} & "
            f"{bf(m['qwc'], 'qwc', u)} & {bf(m['pnc'], 'pnc', u)} & {m['hf']} & {m['t']:.2f} \\\\"
        )
    t2 += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (out_dir / "table2_algebraic.tex").write_text("\n".join(t2) + "\n")

    t2b = [
        r"\begin{table}[t]",
        r"\caption{Symmetric IBM heavy-hex compilation ratios relative to Bravyi--Kitaev (1.000; median Depth / median CZ, lower is better). Full-Seq and Full-PN use 15 SABRE seeds across all 7 active spaces $\le 16$q (100\% of terms); \textbf{TKET-PN} evaluates external Quantinuum \texttt{pytket} \texttt{PauliSimp} + 5-seed \texttt{ibm\_kingston} routing across the 14 representative rows; T600 and T200 cover the 4 active spaces at 20--24q (600 and 200 largest terms; T200 is \texttt{seed=42}). The bottom row reports the absolute geometric-mean BK depth and CZ counts for direct cross-compiler comparison. Markers follow Table~\ref{tab:algebraic}; bold marks the best among the 18 constrained/external rows (excluding the single-seed unconstrained \texttt{HFCS} ablation above the reference row).}\label{tab:heavyhex}",
        r"\centering",
        r"\fontsize{6.5}{7.9}\selectfont",
        r"\setlength{\tabcolsep}{1.0pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccc@{}}",
        r"\toprule",
        r"Method & Full-Seq & Full-PN & TKET-PN & T600-Seq & T600-PN & T200-Seq \\",
        r"\midrule",
    ]
    for idx, (k, disp) in enumerate(METHOD_DISPLAY):
        if idx in (9, 14, 18):
            t2b.append(r"\midrule")
        m = mc_map[k]
        u = (k == "HFCS (Unr. 9-Class)")
        tk_cell = f"{bf(m['tkd'], 'tkd', u, 2)}/{bf(m['tkc'], 'tkc', u, 2)}" if m["tkd"] is not None else "--"
        t2b.append(
            f"{disp} & {bf(m['fsd'], 'fsd', u, 2)}/{bf(m['fsc'], 'fsc', u, 2)} & "
            f"{bf(m['fpd'], 'fpd', u, 2)}/{bf(m['fpc'], 'fpc', u, 2)} & "
            f"{tk_cell} & "
            f"{bf(m['tsd'], 'tsd', u, 2)}/{bf(m['tsc'], 'tsc', u, 2)} & "
            f"{bf(m['tpd'], 'tpd', u, 2)}/{bf(m['tpc'], 'tpc', u, 2)} & "
            f"{bf(m['t2d'], 't2d', u, 2)}/{bf(m['t2c'], 't2c', u, 2)} \\\\"
        )
    # Absolute geometric-mean BK depth / CZ reference row
    tk_by_name = {s["molecule"]: s for s in tket["systems"]}
    def _gm_abs(vals):
        return int(round(float(np.exp(np.mean([math.log(v) for v in vals])))))
    bk_fs_d = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_full_seq"]["dep_med"] for b in full_b])
    bk_fs_c = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_full_seq"]["cz_med"] for b in full_b])
    bk_fp_d = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_full_pn"]["dep_med"] for b in full_b])
    bk_fp_c = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_full_pn"]["cz_med"] for b in full_b])
    bk_tk_d = _gm_abs([tk_by_name[b["molecule"]]["methods"]["Bravyi-Kitaev"]["dep_med_mean"] for b in full_b])
    bk_tk_c = _gm_abs([tk_by_name[b["molecule"]]["methods"]["Bravyi-Kitaev"]["cz_med_mean"] for b in full_b])
    bk_t6s_d = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_top600_seq"]["dep_med"] for b in big_b])
    bk_t6s_c = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_top600_seq"]["cz_med"] for b in big_b])
    bk_t6p_d = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_top600_pn"]["dep_med"] for b in big_b])
    bk_t6p_c = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_top600_pn"]["cz_med"] for b in big_b])
    bk_t2s_d = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_top200_seq"]["dep_med"] for b in big_b])
    bk_t2s_c = _gm_abs([b["methods"]["Bravyi-Kitaev"]["hh_top200_seq"]["cz_med"] for b in big_b])
    t2b.append(r"\midrule")
    t2b.append(
        rf"BK abs.\ GM & {fmt_int(bk_fs_d)}/{fmt_int(bk_fs_c)} & {fmt_int(bk_fp_d)}/{fmt_int(bk_fp_c)} & "
        rf"{fmt_int(bk_tk_d)}/{fmt_int(bk_tk_c)} & {fmt_int(bk_t6s_d)}/{fmt_int(bk_t6s_c)} & "
        rf"{fmt_int(bk_t6p_d)}/{fmt_int(bk_t6p_c)} & {fmt_int(bk_t2s_d)}/{fmt_int(bk_t2s_c)} \\"
    )
    t2b += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (out_dir / "table3_heavyhex.tex").write_text("\n".join(t2b) + "\n")

    # =====================================================================
    # TABLE 4: Exact Z2 Qubit Tapering + 3-Seed Alpha Sensitivity
    # =====================================================================
    sw = comp["alpha_sensitivity_sweep"]
    min_wl1_sw = min(v["gmean_wL1"] for v in sw.values())
    min_seq_sw = min(v["gmean_seq_depth"] for v in sw.values())
    min_pn_sw = min(v["gmean_pn_depth"] for v in sw.values())
    tap_cols = ["Bravyi-Kitaev", "HATT (Official)", "Yu-SA (Unr. 9-Class)", "Yu-SA (5-Class)", "SA-5Class (L)", "HFCS (Default)"]

    def tap_val(b, k):
        if k in stoch_set and "stochastic_5seed_spreads" in b:
            sp = b["stochastic_5seed_spreads"][k]
            return sp["z2_w_L1_mean"], int(round(sp["z2_pn_cnots_mean"]))
        z = b["methods"][k]["z2_tapering"]
        return z["w_L1"], z["pn_cnots"]

    def gmean_tap(k, idx):
        return float(np.exp(np.mean([math.log(tap_val(b, k)[idx] / tap_val(b, "Bravyi-Kitaev")[idx]) for b in full_b])))

    t3 = [
        r"\begin{table}[t]",
        r"\caption{Post-$\mathbb{Z}_2$-tapering $\bar{w}_{L_1}$ (and Pauli-network CNOT count) across all 7 active spaces $\le 16$q (top; 5-seed means for starred methods; omitted baselines \texttt{JW-Fiedler} [$0.860$], \texttt{Bonsai-HH} [$0.843$], \texttt{HATT-Weighted} [$0.825$], \texttt{pRSD-B3}$^\ast$ [$0.822$], and \texttt{pRSD-B5}$^\ast$ [$0.815$] are archived in JSON), and 3-seed $\alpha_{\mathrm{avg}}$ sensitivity across 4 systems (bottom; OXA 8q, LiH 10q, H$_2$O 12q, N$_2$ 12q). Tapered reference energies agree to $<10^{-9}\;\mathrm{Ha}$. Bold marks the lowest post-tapering $\bar{w}_{L_1}$ among the six displayed columns (and best column entry in the bottom sweep).}\label{tab:tapering_alpha}",
        r"\centering",
        r"\fontsize{6.4}{7.8}\selectfont",
        r"\setlength{\tabcolsep}{1.0pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccc@{}}",
        r"\toprule",
        r"Active space ($n{\to}n'$) & BK & HATT & Yu-9C$^\ast$ & Yu-5C$^\ast$ & SA-5C$^\ast$ & HFCS$^\ast$ \\",
        r"\midrule",
    ]
    for b in full_b:
        n0 = b["n_qubits"]
        nt = b["methods"]["HFCS (Default)"]["z2_tapering"]["n_qubits_tapered"]
        short = b["molecule"].split("_")[0].replace("OXA-MA+CO2", "OXA").replace("H2O", r"H$_2$O").replace("N2", r"N$_2$").replace("CO2", r"CO$_2$")
        best_all = min(tap_val(b, k)[0] for k in tap_cols)
        cells = []
        for k in tap_cols:
            tw, tc = tap_val(b, k)
            ws = rf"\textbf{{{tw:.2f}}}" if abs(round(tw, 2) - round(best_all, 2)) < 1e-3 else f"{tw:.2f}"
            cells.append(f"{ws} ({fmt_int(tc)})")
        t3.append(f"{short} ({n0}$\\to${nt}q) & " + " & ".join(cells) + r" \\")
    t3.append(r"\midrule")
    best_gm = min(gmean_tap(k, 0) for k in tap_cols)
    gm_cells = []
    for k in tap_cols:
        gw, gc = gmean_tap(k, 0), gmean_tap(k, 1)
        ws = rf"\textbf{{{gw:.3f}}}" if abs(gw - best_gm) < 5e-4 else f"{gw:.3f}"
        gm_cells.append(f"{ws} ({gc:.3f})")
    t3.append(r"Geom.\ mean ($\times$BK) & " + " & ".join(gm_cells) + r" \\")
    t3 += [
        r"\botrule",
        r"\end{tabular*}",
        r"\vspace{5pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccc@{}}",
        r"\toprule",
        r"$\alpha_{\mathrm{avg}}$ sweep (4 systems) & $0.0$ & $0.1$ & $0.25$ & \textbf{0.35} & $0.5$ & $1.0$ \\",
        r"\midrule",
    ]
    a_keys = list(sw.keys())
    min_qwc_sw = min(v["gmean_qwc"] for v in sw.values())
    r_w1 = [rf"\textbf{{{sw[a]['gmean_wL1']:.4f}}}" if abs(sw[a]["gmean_wL1"] - min_wl1_sw) < 1e-4 else f"{sw[a]['gmean_wL1']:.4f}" for a in a_keys]
    r_wa = [f"{sw[a]['gmean_wavg']:.3f}" for a in a_keys]
    r_qw = [rf"\textbf{{{int(round(sw[a]['gmean_qwc']))}}}" if abs(sw[a]["gmean_qwc"] - min_qwc_sw) < 0.05 else f"{int(round(sw[a]['gmean_qwc']))}" for a in a_keys]
    r_sd = [rf"\textbf{{{fmt_int(int(round(sw[a]['gmean_seq_depth'])))}}}" if abs(sw[a]["gmean_seq_depth"] - min_seq_sw) < 0.5 else fmt_int(int(round(sw[a]["gmean_seq_depth"]))) for a in a_keys]
    r_pd = [rf"\textbf{{{fmt_int(int(round(sw[a]['gmean_pn_depth'])))}}}" if abs(sw[a]["gmean_pn_depth"] - min_pn_sw) < 0.5 else fmt_int(int(round(sw[a]["gmean_pn_depth"]))) for a in a_keys]
    t3.append(r"3-seed $\bar{w}_{L_1}$ & " + " & ".join(r_w1) + r" \\")
    t3.append(r"3-seed $\bar{w}_{\mathrm{avg}}$ & " + " & ".join(r_wa) + r" \\")
    t3.append(r"3-seed QWC groups & " + " & ".join(r_qw) + r" \\")
    t3.append(r"Sequential depth & " + " & ".join(r_sd) + r" \\")
    t3.append(r"Pauli-network depth & " + " & ".join(r_pd) + r" \\")
    t3 += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (out_dir / "table4_alpha_tapering.tex").write_text("\n".join(t3) + "\n")

    # =====================================================================
    # TABLE 5 (Symmetric 5-Seed qDRIFT) & TABLE 6 (Symmetric 5-Seed ADAPT-VQE)
    # =====================================================================
    oxa_lt = aer["OXA_8q"]["methods"]["HFCS (Default)"]["qdrift_branched"]["qdrift_lambda_t"]
    oxa_es = aer["OXA_8q"]["methods"]["HFCS (Default)"]["qdrift_branched"]["qdrift_error_scale_2lam2t2_over_N"]
    lih_lt = aer["LiH_10q"]["methods"]["HFCS (Default)"]["qdrift_branched"]["qdrift_lambda_t"]
    lih_es = aer["LiH_10q"]["methods"]["HFCS (Default)"]["qdrift_branched"]["qdrift_error_scale_2lam2t2_over_N"]

    AER_METHODS = [
        ("Jordan-Wigner", "Jordan--Wigner"),
        ("JW-Fiedler", "JW-Fiedler"),
        ("Bravyi-Kitaev", "Bravyi--Kitaev"),
        ("JKMN-Sibling", "JKMN-Sibling"),
        ("Bonsai-HH (BFS)", "Bonsai-HH (BFS)"),
        ("HATT (Official)", "HATT (Official)"),
        ("Yu-SA (Unr. 9-Class)", r"Yu-SA (9C)$^\ast$"),
        ("Yu-SA (5-Class)", r"Yu-SA (5C)$^\ast$"),
        ("HATT-Weighted", "HATT-Weighted"),
        ("SA-5Class (L)", r"SA-5C ($\mathcal{L}$)$^\ast$"),
        ("RSD-5Class (Best-5)", r"pRSD-5C (B5)$^\ast$"),
        ("HFCS (Default)", r"\textbf{HFCS (Def.)}$^\ast$"),
    ]

    t4 = [
        r"\begin{table}[t]",
        rf"\caption{{Calibrated IBM Heron r2 routed 30-trajectory qDRIFT sampled-circuit fidelity ($N_{{\mathrm{{steps}}}}=20$, $t=0.3$; algorithmic scale $2(\Lambda t)^2/N={oxa_es:.2f}$ on 8q, ${lih_es:.2f}$ on 10q). Starred rows ($^\ast$) report 5-seed means with [min--max] seed spread across all five stochastic methods; deterministic rows report mean $\pm 95\%$ trajectory CI. Bold marks the highest mean fidelity per column.}}\label{{tab:qdrift_aer}}",
        r"\centering",
        r"\fontsize{7.3}{8.7}\selectfont",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccc@{}}",
        r"\toprule",
        r"& \multicolumn{2}{c}{Branched Heavy-Hex (30 trajs)} & \multicolumn{2}{c}{1D Linear Chain (30 trajs)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Method & Routed CZ & Fidelity & Routed CZ & Fidelity \\",
        r"\midrule",
    ]
    for si, (skey, stitle) in enumerate([
        ("OXA_8q", rf"\multicolumn{{5}}{{l}}{{\textit{{8-Qubit OXA-MA+CO$_2$ ($\Lambda t={oxa_lt:.2f}$)}}}} \\"),
        ("LiH_10q", rf"\multicolumn{{5}}{{l}}{{\textit{{10-Qubit Stretched LiH ($\Lambda t={lih_lt:.2f}$)}}}} \\"),
    ]):
        if si > 0:
            t4.append(r"\midrule")
        t4.append(stitle)
        md = aer[skey]["methods"]
        sps = aer[skey]["stochastic_5seed_aer_spreads"]

        def _qmean(k, topo):
            if k in aer_stoch:
                return sps[k][f"{topo}_fid_mean"], sps[k][f"{topo}_cz_mean"]
            return md[k][topo]["noisy_state_fidelity_mean"], md[k][topo]["routed_cz_mean"]

        b_brf = max(_qmean(k, "qdrift_branched")[0] for k, _ in AER_METHODS)
        b_lnf = max(_qmean(k, "qdrift_linear")[0] for k, _ in AER_METHODS)
        for idx_a, (k, disp) in enumerate(AER_METHODS):
            if idx_a == 8:
                t4.append(r"\cmidrule(lr){1-5}")
            bf_m, b_cz = _qmean(k, "qdrift_branched")
            lf_m, l_cz = _qmean(k, "qdrift_linear")
            if k in aer_stoch:
                sp = sps[k]
                s_bf = f"{bf_m:.3f} [{sp['qdrift_branched_fid_min']:.3f}--{sp['qdrift_branched_fid_max']:.3f}]"
                s_lf = f"{lf_m:.3f} [{sp['qdrift_linear_fid_min']:.3f}--{sp['qdrift_linear_fid_max']:.3f}]"
            else:
                qb, ql = md[k]["qdrift_branched"], md[k]["qdrift_linear"]
                hb = qb["noisy_state_fidelity_ci95"][1] - bf_m
                hl = ql["noisy_state_fidelity_ci95"][1] - lf_m
                s_bf = f"{bf_m:.3f}$\\pm${hb:.3f}"
                s_lf = f"{lf_m:.3f}$\\pm${hl:.3f}"
            if abs(round(bf_m, 3) - round(b_brf, 3)) < 5e-4:
                s_bf = rf"\textbf{{{s_bf}}}"
            if abs(round(lf_m, 3) - round(b_lnf, 3)) < 5e-4:
                s_lf = rf"\textbf{{{s_lf}}}"
            t4.append(f"{disp} & {b_cz:.1f} & {s_bf} & {l_cz:.1f} & {s_lf} \\\\")
    t4 += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (out_dir / "table5_qdrift.tex").write_text("\n".join(t4) + "\n")

    t5 = [
        r"\begin{table}[t]",
        r"\caption{Calibrated IBM Heron r2 routed Qubit-ADAPT-VQE energy errors (mHa; three-point Richardson ZNE, $\lambda\in\{1,3,5\}$, $0$ residual d.o.f.). Starred rows ($^\ast$) report 5-seed means with [min--max] TREX spread across all five stochastic methods. Ideal-TREX sets $p_{\mathrm{ro}}=0$; RO retains calibrated $p_{\mathrm{ro}}=1.17\%$. All 0-CZ methods keep $0$ \texttt{HF-CZ}; unrestricted \texttt{Yu-SA (9C)}$^\ast$ incurs $0$--$2$ \texttt{HF-CZ} on 10q LiH. Bold marks the lowest ideal-TREX error per column.}\label{tab:vqe_aer}",
        r"\centering",
        r"\fontsize{6.9}{8.3}\selectfont",
        r"\setlength{\tabcolsep}{1.7pt}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lcccccc@{}}",
        r"\toprule",
        r"Method & Br/Lin CZ & Br TREX & Lin TREX & Br/Lin RO & QWC \\",
        r"\midrule",
    ]
    for si, (skey, stitle) in enumerate([
        ("OXA_8q", r"\multicolumn{6}{l}{\textit{8-Qubit OXA-MA+CO$_2$ (6 layers, ideal VQE $0.48\;\mathrm{mHa}$, correlation gap $54.50\;\mathrm{mHa}$)}} \\"),
        ("LiH_10q", r"\multicolumn{6}{l}{\textit{10-Qubit Stretched LiH (4 layers, ideal VQE $1.30\;\mathrm{mHa}$, correlation gap $27.94\;\mathrm{mHa}$)}} \\"),
    ]):
        if si > 0:
            t5.append(r"\midrule")
        t5.append(stitle)
        md = aer[skey]["methods"]
        sps = aer[skey]["stochastic_5seed_aer_spreads"]

        def _vrow(k):
            if k in aer_stoch:
                sp = sps[k]
                return (
                    sp["vqe_branched_cz_mean"], sp["vqe_linear_cz_mean"],
                    sp["vqe_branched_trex_mean"], sp["vqe_branched_trex_min"], sp["vqe_branched_trex_max"],
                    sp["vqe_linear_trex_mean"], sp["vqe_linear_trex_min"], sp["vqe_linear_trex_max"],
                    sp["vqe_branched_ro_mean"], sp["vqe_linear_ro_mean"], sp["qwc_mean"], True,
                )
            vb, vl = md[k]["vqe_branched"], md[k]["vqe_linear"]
            return (
                vb["routed_hh_cz"], vl["routed_hh_cz"],
                vb["trex_rich_zne_mHa"], None, None,
                vl["trex_rich_zne_mHa"], None, None,
                vb["ro_rich_zne_mHa"], vl["ro_rich_zne_mHa"], md[k]["qwc"], False,
            )

        rows_v = {k: _vrow(k) for k, _ in AER_METHODS}
        b_brv = min(rows_v[k][2] for k, _ in AER_METHODS)
        b_lnv = min(rows_v[k][5] for k, _ in AER_METHODS)
        for idx_a, (k, disp) in enumerate(AER_METHODS):
            if idx_a == 8:
                t5.append(r"\cmidrule(lr){1-6}")
            bc, lc, bt, bmn, bmx, lt, lmn, lmx, bro, lro, qwc, is_s = rows_v[k]
            cz_s = f"{bc:.0f}/{lc:.0f}"
            s_bt = f"{bt:.1f} [{bmn:.1f}--{bmx:.1f}]" if is_s else f"{bt:.1f}"
            s_lt = f"{lt:.1f} [{lmn:.1f}--{lmx:.1f}]" if is_s else f"{lt:.1f}"
            if abs(round(bt, 1) - round(b_brv, 1)) < 0.05:
                s_bt = rf"\textbf{{{s_bt}}}"
            if abs(round(lt, 1) - round(b_lnv, 1)) < 0.05:
                s_lt = rf"\textbf{{{s_lt}}}"
            qwc_s = f"{qwc:.0f}" if is_s else f"{int(qwc)}"
            t5.append(f"{disp} & {cz_s} & {s_bt} & {s_lt} & {bro:.1f}/{lro:.1f} & {qwc_s} \\\\")
    t5 += [r"\botrule", r"\end{tabular*}", r"\end{table}"]
    (out_dir / "table6_vqe.tex").write_text("\n".join(t5) + "\n")
    print(f"Generated all 6 streamlined Springer QIP tables cleanly in {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate all 6 Springer QIP LaTeX tables from JSON.")
    parser.add_argument("--comp-json", type=Path, default=DATA / "v3_comprehensive_benchmarks.json")
    parser.add_argument("--aer-json", type=Path, default=DATA / "v3_routed_noise_and_qdrift.json")
    parser.add_argument("--tket-json", type=Path, default=DATA / "v3_tket_pauli_network.json")
    parser.add_argument("--out-dir", type=Path, default=HERE / "reproduced_qip_tables")
    args = parser.parse_args()
    generate_qip_tables(args.comp_json, args.aer_json, args.tket_json, args.out_dir)


if __name__ == "__main__":
    main()
