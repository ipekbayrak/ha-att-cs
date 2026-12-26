#!/usr/bin/env python3
"""
Symmetric 5-Base-Seed Sweep (seeds 42, 142, 242, 342, 442) Across the 6 Primary Stochastic Methods
for ha-att-cs v0.3.3 (benchmark schema v3.4):
  - SA-5Class (L)
  - Yu-SA (5-Class)
  - Yu-SA (Unr. 9-Class)
  - RSD-5Class (Best-3)  [5 non-overlapping 3-run blocks: b_sd..b_sd+2]
  - RSD-5Class (Best-5)  [5 non-overlapping 5-run blocks: b_sd..b_sd+4]
  - HFCS (Default)       [full algebraic + QWC + PN-CNOT + Z2 tapering + routed 5-seed spread]

Also adds exact non-parametric Wilcoxon signed-rank + Holm-Bonferroni statistics and
8q Linear ADAPT-VQE per-seed routed CZ diagnostics to the Aer JSON. By default writes to
separate ``reproduced_*`` JSON paths so committed manuscript archives are never overwritten
unless ``--out-comp-json`` / ``--out-aer-json`` are explicitly passed.
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import wilcoxon
from qiskit import transpile

from ha_att_cs import (
    FermionHamiltonian,
    HFCSMapper,
    yu_simulated_annealing,
    standalone_rsd,
    compute_hamiltonian_metrics,
    taper_z2_symmetries,
    hf_entanglement_bits,
    hf_state_circuit,
    pauli_network_cnot_count,
)
from run_v3_benchmarks import (
    DATA,
    build_cas_fham,
    load_oxama_co2_atoms,
    _run_symmetric_routing_batch,
)

BASE_SEEDS = (42, 142, 242, 342, 442)
HERE = Path(__file__).resolve().parent
CHOSEN_ALPHA = 0.35
STOCHASTIC_METHODS = [
    "Yu-SA (Unr. 9-Class)",
    "Yu-SA (5-Class)",
    "SA-5Class (L)",
    "RSD-5Class (Best-3)",
    "RSD-5Class (Best-5)",
    "HFCS (Default)",
]


def _holm(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        running = max(running, val)
        adj[int(idx)] = round(running, 6)
    return adj


def _compute_wilcoxon_and_vqe_cz(aer_in_path: Path, aer_out_path: Path):
    aer = json.loads(aer_in_path.read_text())
    nonL_methods = [
        "Jordan-Wigner", "JW-Fiedler", "Bravyi-Kitaev", "JKMN-Sibling",
        "Bonsai-HH (BFS)", "HATT (Official)", "Yu-SA (Unr. 9-Class)", "Yu-SA (5-Class)",
    ]
    all_methods = nonL_methods + ["HATT-Weighted", "SA-5Class (L)", "RSD-5Class (Best-5)"]

    w_summary = {}
    for label, use_mean in [("HFCS (Default)", False), ("HFCS (5-Seed Mean)", True)]:
        all_rows, nonL_rows = [], []
        for sk in ["OXA_8q", "LiH_10q"]:
            for panel in ["qdrift_branched", "qdrift_linear"]:
                if not use_mean:
                    x = np.array(aer[sk]["methods"]["HFCS (Default)"][panel]["per_trajectory_fidelities"])
                else:
                    arrs = [
                        np.array(aer[sk]["hfcs_5seed_aer_spread"]["per_seed"][str(s)][f"{panel}_per_traj"])
                        for s in BASE_SEEDS
                    ]
                    x = np.mean(arrs, axis=0)
                for m in all_methods:
                    y = np.array(aer[sk]["methods"][m][panel]["per_trajectory_fidelities"])
                    diff = x - y
                    md = float(np.mean(diff))
                    if np.allclose(diff, 0.0):
                        p = 1.0
                    else:
                        _, p = wilcoxon(diff, alternative="two-sided")
                    row = (sk, panel, m, md, float(p))
                    all_rows.append(row)
                    if m in nonL_methods:
                        nonL_rows.append(row)
        adj_all = _holm([r[4] for r in all_rows])
        adj_nonL = _holm([r[4] for r in nonL_rows])
        w_summary[label] = {
            "n_all_comparisons": len(all_rows),
            "all_holm_sig_pos": sum(1 for r, pa in zip(all_rows, adj_all) if pa < 0.05 and r[3] > 0),
            "all_nonL_holm_sig_pos": sum(
                1 for r, pa in zip(all_rows, adj_all) if pa < 0.05 and r[3] > 0 and r[2] in nonL_methods
            ),
            "n_nonL_comparisons": len(nonL_rows),
            "nonL_subset_holm_sig_pos": sum(1 for r, pa in zip(nonL_rows, adj_nonL) if pa < 0.05 and r[3] > 0),
            "all_nonL_non_sig": [
                [r[0], r[1], r[2], round(r[4], 5), pa]
                for r, pa in zip(all_rows, adj_all)
                if r[2] in nonL_methods and pa >= 0.05
            ],
            "subset_nonL_non_sig": [
                [r[0], r[1], r[2], round(r[4], 5), pa]
                for r, pa in zip(nonL_rows, adj_nonL)
                if pa >= 0.05
            ],
        }
    aer["wilcoxon_holm_summary"] = w_summary

    # Record per-seed 8q HFCS mapping diagnostics (seed_mapping, w_avg, QWC, routed VQE CZ/depth, ZNE lambdas)
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from qiskit_aer import AerSimulator
    from run_v3_routed_noise_and_qdrift import (
        run_qubit_adapt_vqe,
        _route_vqe,
        build_branched_subgraph_cm,
        induced_subgraph_cm,
        build_kingston_noise_model,
        LINEAR_CHAIN_10Q,
    )
    fham8 = build_cas_fham(load_oxama_co2_atoms(), "sto-3g", 4, 4, "OXA-MA+CO2_8q")
    e_casci_8 = float(aer["OXA_8q"]["e_casci_ha"])
    nm, np_p = build_kingston_noise_model()
    sim = AerSimulator(method="density_matrix", noise_model=nm, max_parallel_threads=1)
    br_cm, br_edges, _ = build_branched_subgraph_cm(8, start_phys=105)
    lin_cm, lin_edges = induced_subgraph_cm(LINEAR_CHAIN_10Q[:8])
    diag_8q = {}
    for s in BASE_SEEDS:
        mp = HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, n_rsd_restarts=5, seed=s).optimize(fham8)
        qh = mp.map_hamiltonian(fham8)
        met = compute_hamiltonian_metrics(qh, compute_qwc=True)
        qc_hf, ans_ops, params, hf_cz_v, n_lay, ideal_err = run_qubit_adapt_vqe(mp, fham8, e_casci_8)
        v_br = _route_vqe(qc_hf, ans_ops, params, br_cm, br_edges, qh, 8, e_casci_8, ideal_err, sim, np_p["ro_err_median"], hf_cz_v, n_lay)
        v_ln = _route_vqe(qc_hf, ans_ops, params, lin_cm, lin_edges, qh, 8, e_casci_8, ideal_err, sim, np_p["ro_err_median"], hf_cz_v, n_lay)
        diag_8q[str(s)] = {
            "seed_mapping": mp.metadata.get("seed_mapping"),
            "w_L1": round(met["l1_weighted_pauli_weight"], 4),
            "w_avg": round(met["avg_pauli_weight"], 4),
            "qwc": met["qwc_measurement_groups"],
            "adapt_layers": n_lay,
            "vqe_branched_cz": v_br["routed_hh_cz"],
            "vqe_branched_depth": v_br["routed_hh_depth"],
            "vqe_branched_lam135": v_br["trex_lam1_3_5_mHa"],
            "vqe_linear_cz": v_ln["routed_hh_cz"],
            "vqe_linear_depth": v_ln["routed_hh_depth"],
            "vqe_linear_lam135": v_ln["trex_lam1_3_5_mHa"],
            "vqe_linear_trex_mHa": v_ln["trex_rich_zne_mHa"],
        }
        print(
            f"  8q VQE diag seed {s}: map={diag_8q[str(s)]['seed_mapping']} | "
            f"Lin CZ={v_ln['routed_hh_cz']} dep={v_ln['routed_hh_depth']} lam={v_ln['trex_lam1_3_5_mHa']} rich={v_ln['trex_rich_zne_mHa']} | "
            f"Br CZ={v_br['routed_hh_cz']} dep={v_br['routed_hh_depth']} | QWC={met['qwc_measurement_groups']}",
            flush=True,
        )
    aer["OXA_8q"]["hfcs_5seed_vqe_diagnostics"] = diag_8q
    aer_out_path.write_text(json.dumps(aer, indent=2))
    print(f"Wrote {aer_out_path} with Wilcoxon summary & 8q VQE seed diagnostics!", flush=True)


def _eval_mapping_algebraic(mp, fham, n: int, dt_opt: float) -> Tuple[Dict, Dict]:
    qh = mp.map_hamiltonian(fham)
    met = compute_hamiltonian_metrics(qh, compute_qwc=True)
    pn_cnot = pauli_network_cnot_count(qh)
    ent = hf_entanglement_bits(mp)
    qc_hf = transpile(hf_state_circuit(mp, fham.nelec), basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=42)
    hf_cz = int(qc_hf.count_ops().get("cz", 0))
    rec = {
        "w_L1": round(met["l1_weighted_pauli_weight"], 4),
        "w_avg": round(met["avg_pauli_weight"], 4),
        "L": round(met["l1_weighted_pauli_weight"] + CHOSEN_ALPHA * met["avg_pauli_weight"], 4),
        "qwc": int(met["qwc_measurement_groups"]),
        "pn_cnot": int(pn_cnot),
        "hf_prep_cz": hf_cz,
        "time_sec": round(float(dt_opt), 3),
    }
    if n <= 16:
        tap = taper_z2_symmetries(mp, fham)
        t_met = compute_hamiltonian_metrics(tap.tapered_qham, compute_qwc=False)
        rec["z2_w_L1"] = round(t_met["l1_weighted_pauli_weight"], 4)
        rec["z2_pn_cnots"] = int(pauli_network_cnot_count(tap.tapered_qham))
    return rec, qh


def main():
    parser = argparse.ArgumentParser(description="Run symmetric 5-base-seed sweep for the 6 primary stochastic methods.")
    parser.add_argument("--comp-json", type=Path, default=DATA / "v3_comprehensive_benchmarks.json")
    parser.add_argument("--aer-json", type=Path, default=DATA / "v3_routed_noise_and_qdrift.json")
    parser.add_argument("--out-comp-json", type=Path, default=HERE / "reproduced_v3_comprehensive_benchmarks.json")
    parser.add_argument("--out-aer-json", type=Path, default=HERE / "reproduced_v3_routed_noise_and_qdrift.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    t0 = time.time()

    print("=== STEP 1: WILCOXON SIGNED-RANK + 8Q VQE DIAGNOSTICS ===", flush=True)
    _compute_wilcoxon_and_vqe_cz(args.aer_json, args.out_aer_json)

    print("\n=== STEP 2: 5-SEED SYMMETRIC STOCHASTIC BASELINE SWEEP (11 MOLECULES, 6 STOCHASTIC METHODS) ===", flush=True)
    comp = json.loads(args.comp_json.read_text())

    ang_w = math.radians(104.5 / 2.0)
    r_oh = 1.80
    h2o_atoms = [("O", (0.0, 0.0, 0.0)), ("H", (r_oh * math.sin(ang_w), 0.0, r_oh * math.cos(ang_w))), ("H", (-r_oh * math.sin(ang_w), 0.0, r_oh * math.cos(ang_w)))]
    ang_c = math.radians(135.0 / 2.0)
    r_co = 1.28
    co2_atoms = [("C", (0.0, 0.0, 0.0)), ("O", (r_co * math.sin(ang_c), 0.0, r_co * math.cos(ang_c))), ("O", (-r_co * math.sin(ang_c), 0.0, r_co * math.cos(ang_c)))]
    n2_atoms = [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 2.00))]
    lih_atoms = [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.50))]
    oxa_atoms = load_oxama_co2_atoms()

    atom_map = {
        "OXA-MA+CO2_8q": oxa_atoms,
        "LiH_10q": lih_atoms,
        "H2O_12q": h2o_atoms,
        "N2_12q": n2_atoms,
        "CO2_12q": co2_atoms,
        "OXA-MA+CO2_12q": oxa_atoms,
        "H2O_16q": h2o_atoms,
        "N2_20q": n2_atoms,
        "OXA-MA+CO2_20q": oxa_atoms,
        "H2O_24q": h2o_atoms,
        "N2_24q": n2_atoms,
    }

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for b in comp["benchmarks"]:
            name = b["molecule"]
            n = b["n_qubits"]
            is_full = b["full_hh_transpiled"]
            fham = build_cas_fham(atom_map[name], b["basis"], b["ncas"], b["nelecas"], name, tol=b["tol"])
            print(f"\n--- {name} ({n}q, full={is_full}) ---", flush=True)

            runs_by_method: Dict[str, List[Dict]] = {m: [] for m in STOCHASTIC_METHODS}
            qhams_to_route: Dict[str, Dict] = {}

            for b_sd in BASE_SEEDS:
                if b_sd == 42:
                    # Reuse exact archived seed-42 values!
                    for m in STOCHASTIC_METHODS:
                        md = b["methods"][m]
                        rec = {
                            "seed": 42,
                            "w_L1": round(md["l1_weighted_pauli_weight"], 4),
                            "w_avg": round(md["avg_pauli_weight"], 4),
                            "L": round(md["objective_L"], 4),
                            "qwc": int(md["qwc_measurement_groups"]),
                            "pn_cnot": int(md["pauli_network_cnots"]),
                            "hf_prep_cz": int(md["hf_prep_cz"]),
                            "time_sec": round(float(md["opt_time_sec"]), 3),
                        }
                        if is_full:
                            rec["z2_w_L1"] = md["z2_tapering"]["w_L1"]
                            rec["z2_pn_cnots"] = md["z2_tapering"]["pn_cnots"]
                            rec["hh_seq_dep"] = md["hh_full_seq"]["dep_med"]
                            rec["hh_seq_cz"] = md["hh_full_seq"]["cz_med"]
                            rec["hh_pn_dep"] = md["hh_full_pn"]["dep_med"]
                            rec["hh_pn_cz"] = md["hh_full_pn"]["cz_med"]
                        else:
                            rec["hh_seq_dep"] = md["hh_top600_seq"]["dep_med"]
                            rec["hh_seq_cz"] = md["hh_top600_seq"]["cz_med"]
                            rec["hh_pn_dep"] = md["hh_top600_pn"]["dep_med"]
                            rec["hh_pn_cz"] = md["hh_top600_pn"]["cz_med"]
                        runs_by_method[m].append(rec)
                    continue

                # Extra base seed b_sd in (142, 242, 342, 442)
                # 1. Yu-SA (Unr. 9-Class)
                ts = time.time()
                mp_y9 = yu_simulated_annealing(fham, preserve_comp_hf=False, seed=b_sd)
                r_y9, q_y9 = _eval_mapping_algebraic(mp_y9, fham, n, time.time() - ts)
                r_y9["seed"] = b_sd
                runs_by_method["Yu-SA (Unr. 9-Class)"].append(r_y9)
                qhams_to_route[f"Yu-SA (Unr. 9-Class)__{b_sd}"] = q_y9

                # 2. Yu-SA (5-Class)
                ts = time.time()
                mp_y5 = yu_simulated_annealing(fham, preserve_comp_hf=True, seed=b_sd)
                r_y5, q_y5 = _eval_mapping_algebraic(mp_y5, fham, n, time.time() - ts)
                r_y5["seed"] = b_sd
                runs_by_method["Yu-SA (5-Class)"].append(r_y5)
                qhams_to_route[f"Yu-SA (5-Class)__{b_sd}"] = q_y5

                # 3. SA-5Class (L)
                ts = time.time()
                mp_sa = yu_simulated_annealing(fham, alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, seed=b_sd)
                r_sa, q_sa = _eval_mapping_algebraic(mp_sa, fham, n, time.time() - ts)
                r_sa["seed"] = b_sd
                runs_by_method["SA-5Class (L)"].append(r_sa)
                qhams_to_route[f"SA-5Class (L)__{b_sd}"] = q_sa

                # 4 & 5. RSD-5Class (Best-3 & Best-5) using non-overlapping block b_sd..b_sd+4
                rsd_block, rsd_ts = [], []
                for k_off in range(5):
                    tr = time.time()
                    rmp = standalone_rsd(fham, alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, seed=b_sd + k_off)
                    rsd_ts.append(time.time() - tr)
                    rsd_block.append((rmp.metadata["objective_score"], rmp))
                mp_b3 = min(rsd_block[:3], key=lambda t: t[0])[1]
                mp_b5 = min(rsd_block, key=lambda t: t[0])[1]
                r_b3, q_b3 = _eval_mapping_algebraic(mp_b3, fham, n, sum(rsd_ts[:3]))
                r_b3["seed"] = b_sd
                runs_by_method["RSD-5Class (Best-3)"].append(r_b3)
                qhams_to_route[f"RSD-5Class (Best-3)__{b_sd}"] = q_b3

                r_b5, q_b5 = _eval_mapping_algebraic(mp_b5, fham, n, sum(rsd_ts))
                r_b5["seed"] = b_sd
                runs_by_method["RSD-5Class (Best-5)"].append(r_b5)
                qhams_to_route[f"RSD-5Class (Best-5)__{b_sd}"] = q_b5

                # 6. HFCS (Default): algebraic QWC/PN-CNOT/Z2 + reuse exact archived routed values from hfcs_5seed_spread!
                ts = time.time()
                mp_h = HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, n_rsd_restarts=5, seed=b_sd).optimize(fham)
                r_h, _ = _eval_mapping_algebraic(mp_h, fham, n, time.time() - ts)
                r_h["seed"] = b_sd
                # Pull already-routed exact 15-seed values from b["hfcs_5seed_spread"]["runs"]
                h_arch = [x for x in b["hfcs_5seed_spread"]["runs"] if x["seed"] == b_sd][0]
                r_h["time_sec"] = h_arch["time_sec"]
                if is_full:
                    r_h["hh_seq_dep"] = h_arch["hh_full_seq_dep"]
                    r_h["hh_seq_cz"] = h_arch["hh_full_seq_cz"]
                    r_h["hh_pn_dep"] = h_arch["hh_full_pn_dep"]
                    r_h["hh_pn_cz"] = h_arch["hh_full_pn_cz"]
                else:
                    r_h["hh_seq_dep"] = h_arch["hh_top600_seq_dep"]
                    r_h["hh_seq_cz"] = h_arch["hh_top600_seq_cz"]
                    r_h["hh_pn_dep"] = h_arch["hh_top600_pn_dep"]
                    r_h["hh_pn_cz"] = h_arch["hh_top600_pn_cz"]
                runs_by_method["HFCS (Default)"].append(r_h)

            # Symmetric 3-option 15-SABRE-seed routing for all extra baseline seeds (with deduplication!)
            top_k = None if is_full else 600
            seq_res, pn_res = _run_symmetric_routing_batch(pool, qhams_to_route, n, top_k)
            for m in STOCHASTIC_METHODS[:-1]:
                for rec in runs_by_method[m]:
                    if rec["seed"] == 42:
                        continue
                    tag = f"{m}__{rec['seed']}"
                    rec["hh_seq_dep"] = seq_res[tag]["dep_med"]
                    rec["hh_seq_cz"] = seq_res[tag]["cz_med"]
                    rec["hh_pn_dep"] = pn_res[tag]["dep_med"]
                    rec["hh_pn_cz"] = pn_res[tag]["cz_med"]

            spreads = {}
            for m in STOCHASTIC_METHODS:
                rs = runs_by_method[m]
                sp = {
                    "seeds": list(BASE_SEEDS),
                    "w_L1_mean": round(float(np.mean([x["w_L1"] for x in rs])), 4),
                    "w_L1_std": round(float(np.std([x["w_L1"] for x in rs], ddof=1)), 4),
                    "w_avg_mean": round(float(np.mean([x["w_avg"] for x in rs])), 4),
                    "L_mean": round(float(np.mean([x["L"] for x in rs])), 4),
                    "qwc_mean": round(float(np.mean([x["qwc"] for x in rs])), 1),
                    "pn_cnot_mean": round(float(np.mean([x["pn_cnot"] for x in rs])), 1),
                    "hf_prep_cz_min": min(x["hf_prep_cz"] for x in rs),
                    "hf_prep_cz_max": max(x["hf_prep_cz"] for x in rs),
                    "time_max_sec": max(x["time_sec"] for x in rs),
                    "hh_seq_dep_mean": round(float(np.mean([x["hh_seq_dep"] for x in rs])), 1),
                    "hh_seq_cz_mean": round(float(np.mean([x["hh_seq_cz"] for x in rs])), 1),
                    "hh_pn_dep_mean": round(float(np.mean([x["hh_pn_dep"] for x in rs])), 1),
                    "hh_pn_cz_mean": round(float(np.mean([x["hh_pn_cz"] for x in rs])), 1),
                    "runs": rs,
                }
                if is_full:
                    sp["z2_w_L1_mean"] = round(float(np.mean([x["z2_w_L1"] for x in rs])), 4)
                    sp["z2_pn_cnots_mean"] = round(float(np.mean([x["z2_pn_cnots"] for x in rs])), 1)
                spreads[m] = sp
                print(
                    f"  {m:22s} | 5-sd wL1={sp['w_L1_mean']:.3f}+/-{sp['w_L1_std']:.3f} | "
                    f"Seq={sp['hh_seq_dep_mean']:6.0f}({sp['hh_seq_cz_mean']:6.0f}CZ) | "
                    f"PN={sp['hh_pn_dep_mean']:6.0f} | t_max={sp['time_max_sec']:.2f}s",
                    flush=True,
                )
            b["stochastic_5seed_spreads"] = spreads

    comp["schema_version"] = "3.4"
    comp["stochastic_5seed_elapsed_sec"] = round(time.time() - t0, 1)
    comp["stochastic_5seed_methods"] = STOCHASTIC_METHODS
    args.out_comp_json.write_text(json.dumps(comp, indent=2))
    print(f"\nDONE! Saved 5-seed symmetric stochastic spreads to {args.out_comp_json} in {comp['stochastic_5seed_elapsed_sec']:.1f} s!", flush=True)


if __name__ == "__main__":
    main()
