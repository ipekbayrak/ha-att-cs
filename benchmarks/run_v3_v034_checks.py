#!/usr/bin/env python3
"""
v0.3.4 Verification & Follow-Up Checks for ha-att-cs:
  1. Exact non-commuting first-order Trotter error (Sequential vs. external TKET PauliSimp)
     on 8q OXA-MA+CO2 and 10q stretched LiH at t=0.1 and t=0.3 (HF & FCI state infidelity,
     phase-invariant L2 state error, and exact 8q operator spectral norm error).
  2. Exact step-by-step Pass 1 (steepest descent) vs. Pass 2 (5 RSD restarts + polish)
     convergence traces on 12q CO2 and 12q H2O for reproducible figure generation.
  3. Full 5-base-seed sweep (42, 142, 242, 342, 442) for HFCS (No-S_CNOT) across all 11
     active spaces (algebraic, QWC, Z2 tapering, and 15-SABRE-seed heavy-hex routing) so
     the S-CNOT ablation is 100% symmetrically 5-seed compared against default HFCS.

By default writes to separate ``reproduced_*`` JSON paths so committed manuscript archives
are never overwritten unless ``--out-comp`` / ``--out-tket`` are explicitly passed.
"""
import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import run_v3_benchmarks as run_v3

import numpy as np
from scipy.sparse import csc_matrix, eye as speye, kron as spkron
from scipy.sparse.linalg import eigsh, expm_multiply
from scipy.linalg import expm
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator, Statevector

from ha_att_cs import (
    FermionHamiltonian,
    FermionMapping,
    HFCSMapper,
    compute_hamiltonian_metrics,
    taper_z2_symmetries,
    hf_state_circuit,
    pauli_network_cnot_count,
    trotter_circuit,
    jordan_wigner,
    jw_fiedler,
    bravyi_kitaev,
    hatt_official,
    yu_simulated_annealing,
    standalone_rsd,
)
from ha_att_cs.mapper import (
    apply_cnot,
    apply_cz,
    apply_s_gate,
)

DATA = HERE / "data"
BASE_SEEDS = (42, 142, 242, 342, 442)
CHOSEN_ALPHA = 0.35


# ---------------------------------------------------------------------------
# Part 1: Exact non-commuting first-order Trotter error (Seq vs. TKET PauliSimp)
# ---------------------------------------------------------------------------
_P_MATS = {
    (0, 0): csc_matrix(np.array([[1, 0], [0, 1]], dtype=np.complex128)),
    (1, 0): csc_matrix(np.array([[0, 1], [1, 0]], dtype=np.complex128)),
    (0, 1): csc_matrix(np.array([[1, 0], [0, -1]], dtype=np.complex128)),
    (1, 1): csc_matrix(np.array([[0, -1j], [1j, 0]], dtype=np.complex128)),
}


def _qham_to_sparse_matrix(qham: Dict[Tuple[int, int], float], n: int, include_id: bool = False) -> csc_matrix:
    """Build exact 2^n x 2^n sparse Hamiltonian in Qiskit little-endian order (q0 = LSB)."""
    dim = 1 << n
    H = csc_matrix((dim, dim), dtype=np.complex128)
    for (x, z), coeff in qham.items():
        if x == 0 and z == 0:
            if include_id:
                H = H + coeff * speye(dim, dtype=np.complex128, format="csc")
            continue
        # Little-endian: kron(op_{n-1}, ..., op_1, op_0)
        mat = _P_MATS[((x >> (n - 1)) & 1, (z >> (n - 1)) & 1)]
        for q in range(n - 2, -1, -1):
            mat = spkron(mat, _P_MATS[((x >> q) & 1, (z >> q) & 1)], format="csc")
        H = H + coeff * mat
    return H


def _tket_trotter_qiskit(qham: Dict[Tuple[int, int], float], n: int, dt: float) -> QuantumCircuit:
    from pytket.circuit import Circuit, PauliExpBox, Pauli
    from pytket.passes import PauliSimp, SynthesiseTket, CliffordSimp
    from pytket.transform import PauliSynthStrat, CXConfigType
    from pytket.qasm import circuit_to_qasm_str

    pmap = {(0, 0): Pauli.I, (1, 0): Pauli.X, (0, 1): Pauli.Z, (1, 1): Pauli.Y}
    c = Circuit(n)
    items = sorted(((k, v) for k, v in qham.items() if k != (0, 0)), key=lambda kv: (-abs(kv[1]), kv[0]))
    for (x, z), coeff in items:
        active, ps = [], []
        for q in range(n):
            xb, zb = (x >> q) & 1, (z >> q) & 1
            if xb or zb:
                active.append(q)
                ps.append(pmap[(xb, zb)])
        if active:
            c.add_pauliexpbox(PauliExpBox(ps, float(2.0 * dt * coeff / math.pi)), active)
    PauliSimp(strat=PauliSynthStrat.Sets, cx_config=CXConfigType.Tree).apply(c)
    CliffordSimp(allow_swaps=False).apply(c)
    SynthesiseTket().apply(c)
    return QuantumCircuit.from_qasm_str(circuit_to_qasm_str(c))


def _state_errors(psi_ex: np.ndarray, psi_ap: np.ndarray) -> Tuple[float, float]:
    ov = np.vdot(psi_ex, psi_ap)
    fid = min(1.0, float(abs(ov) ** 2))
    infid = max(0.0, 1.0 - fid)
    phase = ov / abs(ov) if abs(ov) > 1e-15 else 1.0 + 0j
    l2 = float(np.linalg.norm(psi_ex - np.conj(phase) * psi_ap))
    return infid, l2


def _spectral_error_mod_phase(U_ex: np.ndarray, U_ap: np.ndarray) -> float:
    tr = np.trace(U_ex.conj().T @ U_ap)
    phase = tr / abs(tr) if abs(tr) > 1e-15 else 1.0 + 0j
    return float(np.linalg.norm(U_ex - np.conj(phase) * U_ap, ord=2))


def run_tket_trotter_error_validation(tket_json_path: Path, out_tket_path: Path) -> Dict:
    print("\n=== PART 1: EXACT NON-COMMUTING FIRST-ORDER TROTTER ERROR (SEQ vs. TKET PAULISIMP) ===", flush=True)
    t0 = time.time()
    oxa_atoms = run_v3.load_oxama_co2_atoms()
    specs = [
        ("OXA-MA+CO2_8q", oxa_atoms, "sto-3g", 4, 4, 1e-6),
        ("LiH_10q", [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.50))], "6-31g", 5, 4, 1e-6),
    ]
    methods = [
        "Bravyi-Kitaev",
        "JW-Fiedler",
        "HATT-Weighted",
        "Yu-SA (5-Class)",
        "RSD-5Class (Best-5)",
        "HFCS (Default)",
    ]
    times = (0.1, 0.3)
    out: Dict = {"times": list(times), "systems": {}}

    for name, atoms, basis, ncas, nelecas, tol in specs:
        fham = run_v3.build_cas_fham(atoms, basis, ncas, nelecas, name, tol=tol)
        n = fham.n_qubits
        e_hf_jw = jordan_wigner(n).hf_energy_analytic(fham)
        print(f"\n  System: {name} ({n}q, E_HF={e_hf_jw:.6f} Ha)", flush=True)
        sys_res: Dict = {"n_qubits": n, "methods": {}}

        for m in methods:
            if m == "Bravyi-Kitaev":
                mp = bravyi_kitaev(n)
            elif m == "JW-Fiedler":
                mp = jw_fiedler(fham)
            elif m == "HATT-Weighted":
                mp = hatt_official(fham, weighted=True)
            elif m == "Yu-SA (5-Class)":
                mp = yu_simulated_annealing(fham, preserve_comp_hf=True, seed=42)
            elif m == "RSD-5Class (Best-5)":
                mp = min(
                    [standalone_rsd(fham, alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, seed=42 + k) for k in range(5)],
                    key=lambda x: x.metadata["objective_score"],
                )
            elif m == "HFCS (Default)":
                mp = HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, n_rsd_restarts=5, seed=42).optimize(fham)
            else:
                raise ValueError(m)

            qham = mp.map_hamiltonian(fham)
            c0 = float(qham.get((0, 0), 0.0))
            H_no_id = _qham_to_sparse_matrix(qham, n, include_id=False)

            # HF and FCI ground states in this exact mapping
            psi_hf = Statevector(hf_state_circuit(mp, fham.nelec)).data
            e_hf_check = float(np.real(np.vdot(psi_hf, H_no_id @ psi_hf))) + c0
            assert abs(e_hf_check - e_hf_jw) < 1e-9, f"HF mismatch {m}: {e_hf_check} vs {e_hf_jw}"
            evals, evecs = eigsh(H_no_id, k=1, which="SA")
            psi_fci = evecs[:, 0]

            # Sanity check O(t^2) scaling on HFCS at t=0.01 vs 0.1
            if m == "HFCS (Default)":
                psi_ex_01 = expm_multiply(-1j * 0.01 * H_no_id, psi_hf)
                qc_s_01 = trotter_circuit(None, dt=0.01, synthesis="linear", qham=qham, n_qubits=n)
                qc_t_01 = _tket_trotter_qiskit(qham, n, 0.01)
                _, l2_s_01 = _state_errors(psi_ex_01, Statevector(psi_hf).evolve(qc_s_01).data)
                _, l2_t_01 = _state_errors(psi_ex_01, Statevector(psi_hf).evolve(qc_t_01).data)
                assert l2_s_01 < 1e-2 and l2_t_01 < 1e-2, f"t=0.01 sign/endian check failed: {l2_s_01}, {l2_t_01}"

            m_rec: Dict = {}
            for dt in times:
                psi_hf_ex = expm_multiply(-1j * dt * H_no_id, psi_hf)
                psi_fci_ex = expm_multiply(-1j * dt * H_no_id, psi_fci)

                qc_seq = trotter_circuit(None, dt=dt, synthesis="linear", qham=qham, n_qubits=n)
                qc_tk = _tket_trotter_qiskit(qham, n, dt)

                seq_hf_inf, seq_hf_l2 = _state_errors(psi_hf_ex, Statevector(psi_hf).evolve(qc_seq).data)
                tk_hf_inf, tk_hf_l2 = _state_errors(psi_hf_ex, Statevector(psi_hf).evolve(qc_tk).data)

                seq_fci_inf, seq_fci_l2 = _state_errors(psi_fci_ex, Statevector(psi_fci).evolve(qc_seq).data)
                tk_fci_inf, tk_fci_l2 = _state_errors(psi_fci_ex, Statevector(psi_fci).evolve(qc_tk).data)

                entry = {
                    "seq_hf_infidelity": round(seq_hf_inf, 7),
                    "tket_hf_infidelity": round(tk_hf_inf, 7),
                    "seq_hf_l2": round(seq_hf_l2, 6),
                    "tket_hf_l2": round(tk_hf_l2, 6),
                    "seq_fci_infidelity": round(seq_fci_inf, 7),
                    "tket_fci_infidelity": round(tk_fci_inf, 7),
                    "seq_fci_l2": round(seq_fci_l2, 6),
                    "tket_fci_l2": round(tk_fci_l2, 6),
                }
                if n <= 8:
                    U_ex = expm(-1j * dt * H_no_id.toarray())
                    U_seq = Operator(qc_seq).data
                    U_tk = Operator(qc_tk).data
                    entry["seq_spectral_err"] = round(_spectral_error_mod_phase(U_ex, U_seq), 6)
                    entry["tket_spectral_err"] = round(_spectral_error_mod_phase(U_ex, U_tk), 6)

                m_rec[f"t={dt}"] = entry
                extra = f" | spec seq={entry['seq_spectral_err']:.4f} tket={entry['tket_spectral_err']:.4f}" if n <= 8 else ""
                print(
                    f"    {m:21s} t={dt:.1f} | HF L2: seq={seq_hf_l2:.4f} tket={tk_hf_l2:.4f} | "
                    f"FCI L2: seq={seq_fci_l2:.4f} tket={tk_fci_l2:.4f}{extra}",
                    flush=True,
                )
            sys_res["methods"][m] = m_rec
        out["systems"][name] = sys_res

    out["elapsed_sec"] = round(time.time() - t0, 2)
    tk_data = json.loads(tket_json_path.read_text())
    tk_data["trotter_error_validation"] = out
    out_tket_path.parent.mkdir(parents=True, exist_ok=True)
    out_tket_path.write_text(json.dumps(tk_data, indent=2))
    print(f"  Saved Trotter error validation -> {out_tket_path} ({out['elapsed_sec']} s)", flush=True)
    return out


# ---------------------------------------------------------------------------
# Part 2: Exact Pass 1 vs. Pass 2 convergence trace (12q CO2 & 12q H2O)
# ---------------------------------------------------------------------------
def _trace_hfcs_on_system(fham: FermionHamiltonian, seed: int = 42) -> Dict:
    """Reproduce exact HFCSMapper(seed=seed) Pass 1 + Pass 2 trajectory step by step."""
    import random

    mapper = HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, n_rsd_restarts=5, seed=seed)
    n = fham.n_qubits
    seeds_list = [
        ("JW-Fiedler", jw_fiedler(fham).gammas),
        ("Jordan-Wigner", jordan_wigner(n).gammas),
        ("Bravyi-Kitaev", bravyi_kitaev(n).gammas),
    ]

    def _greedy_with_trace(g0):
        g = list(g0)
        X, Z, W, C = mapper._to_arrays(fham, g)
        cur = mapper._score_arrays(W, C)
        trace = [round(cur, 5)]
        g_fin, sc_fin, moves, _, _ = mapper._clifford_steepest_descent(fham, g)
        # Replay exact move sequence to record L at each step
        g_cur = list(g0)
        for kind, a, b in moves:
            if kind == "CNOT":
                g_cur = apply_cnot(g_cur, a, b)
            elif kind == "CZ":
                g_cur = apply_cz(g_cur, a, b)
            elif kind == "S_CNOT":
                g_cur = apply_cnot(apply_s_gate(g_cur, b), a, b)
            _, _, Wc, Cc = mapper._to_arrays(fham, g_cur)
            trace.append(round(mapper._score_arrays(Wc, Cc), 5))
        assert abs(trace[-1] - sc_fin) < 1e-4
        return g_fin, sc_fin, trace

    pass1_traces = {}
    best_p1_name, best_p1_sc = "", float("inf")
    for sname, sg in seeds_list:
        _, sc, tr = _greedy_with_trace(sg)
        pass1_traces[sname] = tr
        if sc < best_p1_sc:
            best_p1_sc, best_p1_name = sc, sname

    pass2_restarts = []
    best_p2_idx, best_p2_sc = -1, float("inf")
    for r in range(5):
        sname, sg = seeds_list[r % 3]
        # Replay exact _rsd_descent (polish=False then greedy polish) to capture both phases
        g_rsd, sc_rsd, rsd_moves, _, _ = mapper._rsd_descent(fham, sg, rng_seed=seed + r, polish=False)
        rsd_trace = []
        g_cur = list(sg)
        _, _, W0, C0 = mapper._to_arrays(fham, g_cur)
        rsd_trace.append(round(mapper._score_arrays(W0, C0), 5))
        for kind, a, b in rsd_moves:
            if kind == "CNOT":
                g_cur = apply_cnot(g_cur, a, b)
            elif kind == "CZ":
                g_cur = apply_cz(g_cur, a, b)
            elif kind == "S_CNOT":
                g_cur = apply_cnot(apply_s_gate(g_cur, b), a, b)
            _, _, Wc, Cc = mapper._to_arrays(fham, g_cur)
            rsd_trace.append(round(mapper._score_arrays(Wc, Cc), 5))
        _, sc_pol, pol_trace = _greedy_with_trace(g_rsd)
        full_trace = rsd_trace + pol_trace[1:]
        pass2_restarts.append({
            "restart": r,
            "seed_name": sname,
            "n_rsd_moves": len(rsd_moves),
            "n_polish_moves": len(pol_trace) - 1,
            "final_L": round(sc_pol, 5),
            "trace": full_trace,
        })
        if sc_pol < best_p2_sc:
            best_p2_sc, best_p2_idx = sc_pol, r

    # Verify exact agreement with HFCSMapper.optimize(fham)
    ref = mapper.optimize(fham)
    ref_L = float(ref.metadata["objective_score"])
    assert abs(min(best_p1_sc, best_p2_sc) - ref_L) < 1e-4, f"Trace mismatch: {min(best_p1_sc, best_p2_sc)} vs {ref_L}"
    return {
        "seed": seed,
        "pass1_best_seed": best_p1_name,
        "pass1_best_L": round(best_p1_sc, 5),
        "pass1_traces": pass1_traces,
        "pass2_best_restart": best_p2_idx,
        "pass2_best_L": round(best_p2_sc, 5),
        "pass2_restarts": pass2_restarts,
        "final_L": round(ref_L, 5),
    }


# ---------------------------------------------------------------------------
# Part 3: Symmetric 5-Seed HFCS (No-S_CNOT) Sweep Across All 11 Active Spaces
# ---------------------------------------------------------------------------
def _eval_mapping_algebraic(mp: FermionMapping, fham: FermionHamiltonian, n: int, dt_opt: float) -> Tuple[Dict, Dict]:
    qh = mp.map_hamiltonian(fham)
    met = compute_hamiltonian_metrics(qh, compute_qwc=True)
    pn_cnot = pauli_network_cnot_count(qh)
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


def run_nos_cnot_5seed_and_traces(comp_json_path: Path, out_comp_path: Path, workers: int) -> None:
    t0 = time.time()
    comp = json.loads(comp_json_path.read_text())

    ang_w = math.radians(104.5 / 2.0)
    r_oh = 1.80
    h2o_atoms = [("O", (0.0, 0.0, 0.0)), ("H", (r_oh * math.sin(ang_w), 0.0, r_oh * math.cos(ang_w))), ("H", (-r_oh * math.sin(ang_w), 0.0, r_oh * math.cos(ang_w)))]
    ang_c = math.radians(135.0 / 2.0)
    r_co = 1.28
    co2_atoms = [("C", (0.0, 0.0, 0.0)), ("O", (r_co * math.sin(ang_c), 0.0, r_co * math.cos(ang_c))), ("O", (-r_co * math.sin(ang_c), 0.0, r_co * math.cos(ang_c)))]
    n2_atoms = [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 2.00))]
    lih_atoms = [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.50))]
    oxa_atoms = run_v3.load_oxama_co2_atoms()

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

    print("\n=== PART 2: REAL PASS 1 vs. PASS 2 TRACES (CO2_12q, H2O_12q, N2_12q) ===", flush=True)
    traces = {}
    for b in comp["benchmarks"]:
        if b["molecule"] in ("CO2_12q", "H2O_12q", "N2_12q"):
            fh = run_v3.build_cas_fham(atom_map[b["molecule"]], b["basis"], b["ncas"], b["nelecas"], b["molecule"], tol=b["tol"])
            tr = _trace_hfcs_on_system(fh, seed=42)
            traces[b["molecule"]] = tr
            print(
                f"  {b['molecule']:8s}: Pass1({tr['pass1_best_seed']})={tr['pass1_best_L']:.4f} -> "
                f"Pass2(r={tr['pass2_best_restart']})={tr['pass2_best_L']:.4f} (gain={tr['pass1_best_L']-tr['pass2_best_L']:.4f})",
                flush=True,
            )
    comp["pass1_vs_pass2_traces"] = traces

    print(f"\n=== PART 3: 5-SEED HFCS (No-S_CNOT) SWEEP ACROSS ALL 11 ACTIVE SPACES ({workers} workers) ===", flush=True)
    method = "HFCS (No-S_CNOT)"
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for b in comp["benchmarks"]:
            name = b["molecule"]
            n = b["n_qubits"]
            is_full = b["full_hh_transpiled"]
            fham = run_v3.build_cas_fham(atom_map[name], b["basis"], b["ncas"], b["nelecas"], name, tol=b["tol"])

            runs: List[Dict] = []
            qhams_to_route: Dict[str, Dict] = {}
            for b_sd in BASE_SEEDS:
                if b_sd == 42:
                    md = b["methods"][method]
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
                    runs.append(rec)
                    continue

                ts = time.time()
                mp = HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, allow_s_cnot=False, n_rsd_restarts=5, seed=b_sd).optimize(fham)
                rec, qh = _eval_mapping_algebraic(mp, fham, n, time.time() - ts)
                rec["seed"] = b_sd
                runs.append(rec)
                qhams_to_route[f"{method}__{b_sd}"] = qh

            top_k = None if is_full else 600
            seq_res, pn_res = run_v3._run_symmetric_routing_batch(pool, qhams_to_route, n, top_k)
            for rec in runs:
                if rec["seed"] == 42:
                    continue
                tag = f"{method}__{rec['seed']}"
                rec["hh_seq_dep"] = seq_res[tag]["dep_med"]
                rec["hh_seq_cz"] = seq_res[tag]["cz_med"]
                rec["hh_pn_dep"] = pn_res[tag]["dep_med"]
                rec["hh_pn_cz"] = pn_res[tag]["cz_med"]

            sp = {
                "seeds": list(BASE_SEEDS),
                "w_L1_mean": round(float(np.mean([r["w_L1"] for r in runs])), 4),
                "w_L1_std": round(float(np.std([r["w_L1"] for r in runs], ddof=1)), 4),
                "w_avg_mean": round(float(np.mean([r["w_avg"] for r in runs])), 4),
                "L_mean": round(float(np.mean([r["L"] for r in runs])), 4),
                "qwc_mean": round(float(np.mean([r["qwc"] for r in runs])), 1),
                "pn_cnot_mean": round(float(np.mean([r["pn_cnot"] for r in runs])), 1),
                "hf_prep_cz_min": int(min(r["hf_prep_cz"] for r in runs)),
                "hf_prep_cz_max": int(max(r["hf_prep_cz"] for r in runs)),
                "time_max_sec": round(float(max(r["time_sec"] for r in runs)), 3),
                "hh_seq_dep_mean": round(float(np.mean([r["hh_seq_dep"] for r in runs])), 1),
                "hh_seq_cz_mean": round(float(np.mean([r["hh_seq_cz"] for r in runs])), 1),
                "hh_pn_dep_mean": round(float(np.mean([r["hh_pn_dep"] for r in runs])), 1),
                "hh_pn_cz_mean": round(float(np.mean([r["hh_pn_cz"] for r in runs])), 1),
                "runs": runs,
            }
            if is_full:
                sp["z2_w_L1_mean"] = round(float(np.mean([r["z2_w_L1"] for r in runs])), 4)
                sp["z2_pn_cnots_mean"] = round(float(np.mean([r["z2_pn_cnots"] for r in runs])), 1)
            b["stochastic_5seed_spreads"][method] = sp
            print(
                f"  {name:16s} ({n:2d}q) | No-S_CNOT 5-seed w_L1={sp['w_L1_mean']:.4f}±{sp['w_L1_std']:.4f} | "
                f"Seq dep={sp['hh_seq_dep_mean']:7.1f} cz={sp['hh_seq_cz_mean']:6.1f} | "
                f"HFCS 5-seed w_L1={b['stochastic_5seed_spreads']['HFCS (Default)']['w_L1_mean']:.4f} "
                f"Seq dep={b['stochastic_5seed_spreads']['HFCS (Default)']['hh_seq_dep_mean']:7.1f}",
                flush=True,
            )

    if method not in comp.get("stochastic_5seed_methods", []):
        comp["stochastic_5seed_methods"].append(method)
    comp["nos_cnot_5seed_elapsed_sec"] = round(time.time() - t0, 1)

    # Print GM ratios vs BK comparing 5-seed HFCS (No-S_CNOT) vs 5-seed HFCS (Default)
    def _gm(xs):
        return math.exp(sum(math.log(x) for x in xs) / len(xs))

    for label in ("HFCS (No-S_CNOT)", "HFCS (Default)"):
        wl1 = _gm([b["stochastic_5seed_spreads"][label]["w_L1_mean"] / b["methods"]["Bravyi-Kitaev"]["l1_weighted_pauli_weight"] for b in comp["benchmarks"]])
        wavg = _gm([b["stochastic_5seed_spreads"][label]["w_avg_mean"] / b["methods"]["Bravyi-Kitaev"]["avg_pauli_weight"] for b in comp["benchmarks"]])
        qwc = _gm([b["stochastic_5seed_spreads"][label]["qwc_mean"] / b["methods"]["Bravyi-Kitaev"]["qwc_measurement_groups"] for b in comp["benchmarks"]])
        full_sd = _gm([b["stochastic_5seed_spreads"][label]["hh_seq_dep_mean"] / b["methods"]["Bravyi-Kitaev"]["hh_full_seq"]["dep_med"] for b in comp["benchmarks"] if b["full_hh_transpiled"]])
        full_sc = _gm([b["stochastic_5seed_spreads"][label]["hh_seq_cz_mean"] / b["methods"]["Bravyi-Kitaev"]["hh_full_seq"]["cz_med"] for b in comp["benchmarks"] if b["full_hh_transpiled"]])
        full_pd = _gm([b["stochastic_5seed_spreads"][label]["hh_pn_dep_mean"] / b["methods"]["Bravyi-Kitaev"]["hh_full_pn"]["dep_med"] for b in comp["benchmarks"] if b["full_hh_transpiled"]])
        full_pc = _gm([b["stochastic_5seed_spreads"][label]["hh_pn_cz_mean"] / b["methods"]["Bravyi-Kitaev"]["hh_full_pn"]["cz_med"] for b in comp["benchmarks"] if b["full_hh_transpiled"]])
        t6_sd = _gm([b["stochastic_5seed_spreads"][label]["hh_seq_dep_mean"] / b["methods"]["Bravyi-Kitaev"]["hh_top600_seq"]["dep_med"] for b in comp["benchmarks"] if not b["full_hh_transpiled"]])
        t6_sc = _gm([b["stochastic_5seed_spreads"][label]["hh_seq_cz_mean"] / b["methods"]["Bravyi-Kitaev"]["hh_top600_seq"]["cz_med"] for b in comp["benchmarks"] if not b["full_hh_transpiled"]])
        t6_pd = _gm([b["stochastic_5seed_spreads"][label]["hh_pn_dep_mean"] / b["methods"]["Bravyi-Kitaev"]["hh_top600_pn"]["dep_med"] for b in comp["benchmarks"] if not b["full_hh_transpiled"]])
        t6_pc = _gm([b["stochastic_5seed_spreads"][label]["hh_pn_cz_mean"] / b["methods"]["Bravyi-Kitaev"]["hh_top600_pn"]["cz_med"] for b in comp["benchmarks"] if not b["full_hh_transpiled"]])
        z2w = _gm([b["stochastic_5seed_spreads"][label]["z2_w_L1_mean"] / b["methods"]["Bravyi-Kitaev"]["z2_tapering"]["w_L1"] for b in comp["benchmarks"] if b["full_hh_transpiled"]])
        print(
            f"\n  GM vs BK [{label:18s}]: wL1={wl1:.3f} wAvg={wavg:.3f} QWC={qwc:.3f} Z2={z2w:.3f} | "
            f"Full-Seq={full_sd:.2f}/{full_sc:.2f} Full-PN={full_pd:.2f}/{full_pc:.2f} | "
            f"T600-Seq={t6_sd:.2f}/{t6_sc:.2f} T600-PN={t6_pd:.2f}/{t6_pc:.2f}",
            flush=True,
        )

    out_comp_path.parent.mkdir(parents=True, exist_ok=True)
    out_comp_path.write_text(json.dumps(comp, indent=2))
    print(f"\nSAVED updated comp JSON -> {out_comp_path} in {comp['nos_cnot_5seed_elapsed_sec']} s!", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run v0.3.4 Trotter-error validation, Pass1/2 traces, and 5-seed No-S_CNOT sweep.")
    parser.add_argument("--comp-json", type=Path, default=DATA / "v3_comprehensive_benchmarks.json")
    parser.add_argument("--tket-json", type=Path, default=DATA / "v3_tket_pauli_network.json")
    parser.add_argument("--out-comp", type=Path, default=DATA / "reproduced_v3_comprehensive_benchmarks.json")
    parser.add_argument("--out-tket", type=Path, default=DATA / "reproduced_v3_tket_pauli_network.json")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-trotter", action="store_true", help="Skip Part 1 if already saved in tket JSON.")
    args = parser.parse_args()

    if not args.skip_trotter:
        run_tket_trotter_error_validation(args.tket_json, args.out_tket)
    run_nos_cnot_5seed_and_traces(args.comp_json, args.out_comp, args.workers)


if __name__ == "__main__":
    main()
