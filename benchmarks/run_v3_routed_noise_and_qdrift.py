#!/usr/bin/env python3
"""
ROUTED Heavy-Hex Calibrated IBM Heron r2 Density-Matrix Noise Benchmarks (v0.3.3).

Fixes EVERY Round 5 experimental rigor requirement:
  1. 100% SYMMETRIC candidate synthesis & layout across ALL 12 methods + ALL 5 HFCS seeds:
     - Every qDRIFT and VQE circuit evaluates ALL 3 candidates: (linear, free SABRE),
       (MST, free SABRE), and (MST, fixed subgraph index order 0..n-1) on BOTH Branched
       and 1D Linear heavy-hex subgraphs, selecting the lower-CZ routed circuit.
  2. Evaluates ALL 5 independent HFCS base seeds (42, 142, 242, 342, 442) in Aer qDRIFT & VQE
     on BOTH 8q OXA-MA+CO2 and 10q LiH (both topologies), recording 5-seed mean/std/range
     and paired tests for BOTH seed 42 AND the 5-seed averaged HFCS trajectory fidelities!
  3. Exact PAIRED 95% t-intervals (df=29) + exact two-sided paired p-values + Holm-Bonferroni
     adjusted p-values across both the 32 non-L comparisons and all 44 pairwise comparisons.
  4. Parallelized across worker processes for fast reproducible execution.

By default writes to ``benchmarks/data/reproduced_v3_routed_noise_and_qdrift.json`` so
archived manuscript JSONs are never overwritten unless ``--out`` is passed.
"""
import argparse
import importlib.util
import json
import math
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import t as student_t
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, average_gate_fidelity
from qiskit.transpiler import CouplingMap
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, depolarizing_error, thermal_relaxation_error

from ha_att_cs import (
    FermionHamiltonian,
    FermionMapping,
    HFCSMapper,
    hatt_official,
    yu_simulated_annealing,
    standalone_rsd,
    jordan_wigner,
    jw_fiedler,
    bravyi_kitaev,
    jkmn_ternary_tree,
    compute_hamiltonian_metrics,
    hf_state_circuit,
    pauli_mul,
    pauli_weight,
)
from ha_att_cs.qiskit_adapter import _pairwise_graph_distances, _mst_cnot_edges

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

spec_v3 = importlib.util.spec_from_file_location("run_v3", HERE / "run_v3_benchmarks.py")
run_v3 = importlib.util.module_from_spec(spec_v3)  # type: ignore
spec_v3.loader.exec_module(run_v3)  # type: ignore

CAL_RAW = json.loads((DATA / "ibm_kingston_calibration.json").read_text())["ibm_kingston"]
KINGSTON_EDGES = [(int(u), int(v)) for u, v in CAL_RAW["edges"]]
LINEAR_CHAIN_10Q = [96, 83, 82, 81, 76, 61, 62, 63, 56, 43]
ONE_Q_ERR_NOMINAL = 2.5e-4
NON_L_BASELINES = [
    "Jordan-Wigner",
    "JW-Fiedler",
    "Bravyi-Kitaev",
    "JKMN-Sibling",
    "Bonsai-HH (BFS)",
    "HATT (Official)",
    "Yu-SA (Unr. 9-Class)",
    "Yu-SA (5-Class)",
]


def induced_subgraph_cm(phys_nodes: List[int]) -> Tuple[CouplingMap, List[Tuple[int, int]]]:
    idx = {p: i for i, p in enumerate(phys_nodes)}
    sub_edges = []
    for u, v in KINGSTON_EDGES:
        if u in idx and v in idx:
            sub_edges.append((idx[u], idx[v]))
            sub_edges.append((idx[v], idx[u]))
    s_edges = sorted(set(sub_edges))
    return CouplingMap(s_edges), s_edges


def build_branched_subgraph_cm(n: int, start_phys: int = 105) -> Tuple[CouplingMap, List[Tuple[int, int]], List[int]]:
    adj: Dict[int, set] = {}
    for u, v in KINGSTON_EDGES:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    nodes = [start_phys]
    q = deque([start_phys])
    while len(nodes) < n and q:
        u = q.popleft()
        for v in sorted(adj.get(u, ())):
            if v not in nodes and len(nodes) < n:
                nodes.append(v)
                q.append(v)
    cm, se = induced_subgraph_cm(nodes)
    return cm, se, nodes


def build_kingston_noise_model() -> Tuple[NoiseModel, Dict[str, float]]:
    t1_us = float(CAL_RAW["t1_median_us"])
    t2_us = float(CAL_RAW["t2_median_us"])
    t1, t2 = t1_us * 1e-6, t2_us * 1e-6
    p_1q = ONE_Q_ERR_NOMINAL
    p_2q = float(CAL_RAW["cz_err_median"])
    p_ro = float(CAL_RAW["ro_err_median"])

    th_1q = thermal_relaxation_error(t1, t2, 32e-9)
    th_2q = thermal_relaxation_error(t1, t2, 68e-9).tensor(thermal_relaxation_error(t1, t2, 68e-9))
    res_1q = max(0.0, p_1q - (1.0 - float(average_gate_fidelity(th_1q))))
    res_2q = max(0.0, p_2q - (1.0 - float(average_gate_fidelity(th_2q))))
    err_1q = depolarizing_error(min(1.0, 2.0 * res_1q), 1).compose(th_1q)
    err_2q = depolarizing_error(min(1.0, (4.0 / 3.0) * res_2q), 2).compose(th_2q)

    nm = NoiseModel()
    nm.add_all_qubit_quantum_error(err_1q, ["sx", "x"])
    nm.add_all_qubit_quantum_error(err_2q, ["cz"])
    nm.add_all_qubit_quantum_error(thermal_relaxation_error(t1, t2, 68e-9), ["id"])
    return nm, {
        "snapshot_date": CAL_RAW.get("snapshot_date", "2026-12-25"),
        "cz_err_median": p_2q,
        "one_q_err_nominal": p_1q,
        "ro_err_median": p_ro,
        "t1_median_us": t1_us,
        "t2_median_us": t2_us,
        "t_1q_ns": 32.0,
        "t_2q_ns": 68.0,
    }


def add_idle_ticks_and_fold_cz(tqc: QuantumCircuit, scale: int) -> QuantumCircuit:
    from qiskit.converters import circuit_to_dag

    n = tqc.num_qubits
    out = QuantumCircuit(n)
    dag = circuit_to_dag(tqc)
    for layer in dag.layers():
        sub = layer["graph"]
        ops = list(sub.op_nodes())
        has_2q = any(nd.op.name == "cz" for nd in ops)
        reps = scale if has_2q else 1
        active_q = set()
        for nd in ops:
            qs = [tqc.find_bit(q).index for q in nd.qargs]
            active_q.update(qs)
            if nd.op.name == "cz":
                for _ in range(scale):
                    out.cz(qs[0], qs[1])
            elif nd.op.name != "barrier":
                out.append(nd.op, qs)
        if has_2q:
            for _ in range(reps):
                for q in range(n):
                    if q not in active_q:
                        out.id(q)
    return out


def eval_density_matrix_energy(sim, qc, qham_dict, n_qubits, final_layout, p_ro=0.0) -> float:
    c = qc.copy()
    c.save_density_matrix()
    rho = np.asarray(sim.run(c).result().data(0)["density_matrix"])
    atten = 1.0 - 2.0 * p_ro
    dim = 1 << n_qubits
    idx = np.arange(dim, dtype=np.int64)
    total = 0.0
    for (lx, lz), coeff in qham_dict.items():
        if lx == 0 and lz == 0:
            total += coeff
            continue
        px = pz = 0
        for lq in range(n_qubits):
            pq = final_layout[lq]
            if (lx >> lq) & 1:
                px |= (1 << pq)
            if (lz >> lq) & 1:
                pz |= (1 << pq)
        w = pauli_weight(px, pz)
        scale = (atten ** w) if (p_ro > 0.0 and w > 0) else 1.0
        perm = idx ^ px
        parity = np.zeros(dim, dtype=np.int8)
        for q in range(n_qubits):
            if (pz >> q) & 1:
                parity ^= ((perm >> q) & 1).astype(np.int8)
        sign = np.where(parity == 0, 1.0, -1.0)
        ph = (1j) ** ((px & pz).bit_count() & 3)
        ev = float(np.real(np.sum(rho[perm, idx] * (ph * sign))))
        total += coeff * scale * ev
    return float(total)


def _get_final_logical_to_phys(tqc: QuantumCircuit, n_qubits: int) -> List[int]:
    lay = tqc.layout
    return list(range(n_qubits)) if lay is None else [int(p) for p in lay.final_index_layout()[:n_qubits]]


def run_qubit_adapt_vqe(mp_obj: FermionMapping, fham: FermionHamiltonian, e_casci: float, max_layers: int = 20):
    from scipy.optimize import minimize

    n = fham.n_qubits
    qham = mp_obj.map_hamiltonian(fham)
    dim = 1 << n
    idx_arr = np.arange(dim, dtype=np.int64)

    def apply_p(state, x, z):
        perm = idx_arr ^ x
        parity = np.zeros(dim, dtype=np.int8)
        for q in range(n):
            if (z >> q) & 1:
                parity ^= ((perm >> q) & 1).astype(np.int8)
        sign = np.where(parity == 0, 1.0, -1.0)
        ph = (1j) ** ((x & z).bit_count() & 3)
        return (ph * sign) * state[perm]

    def apply_H(state):
        out = np.zeros_like(state)
        for (px, pz), c in qham.items():
            out += (c * state) if (px == 0 and pz == 0) else (c * apply_p(state, px, pz))
        return out

    pool_masks = set()
    gammas = mp_obj.gammas

    def add_ferm_prod(idxs):
        x, z, p = 0, 0, 0
        for m in idxs:
            gx, gz, gp = gammas[m]
            x, z, p = pauli_mul(x, z, p, gx, gz, gp)
        if x != 0 or z != 0:
            pool_masks.add((x, z))

    ne = fham.nelec
    for i in range(ne):
        for a in range(ne, n):
            for s1 in (0, 1):
                for s2 in (0, 1):
                    add_ferm_prod([2 * a + s1, 2 * i + s2])
    for i in range(ne):
        for j in range(i + 1, ne):
            for a in range(ne, n):
                for b in range(a + 1, n):
                    for sa in (0, 1):
                        for sb in (0, 1):
                            for si in (0, 1):
                                for sj in (0, 1):
                                    if (sa + sb + si + sj) % 2 == 1:
                                        add_ferm_prod([2 * a + sa, 2 * b + sb, 2 * j + sj, 2 * i + si])

    pool = sorted(pool_masks, key=lambda t: ((t[0] | t[1]).bit_count(), t[0], t[1]))
    qc_hf = hf_state_circuit(mp_obj, ne)
    tqc_hf = transpile(qc_hf, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=42)
    hf_cz = int(tqc_hf.count_ops().get("cz", 0))
    sv0 = np.asarray(Statevector.from_instruction(qc_hf).data, dtype=np.complex128)

    ansatz_ops, params = [], []

    def eval_sv(thetas):
        st = sv0.copy()
        for (px, pz), th in zip(ansatz_ops, thetas):
            st = math.cos(th) * st - 1j * math.sin(th) * apply_p(st, px, pz)
        return st

    def cost_and_grad(thetas):
        st = eval_sv(thetas)
        hst = apply_H(st)
        e = float(np.real(np.vdot(st, hst)))
        grads = np.zeros(len(thetas))
        back = hst.copy()
        cur = st.copy()
        for k in range(len(thetas) - 1, -1, -1):
            px, pz = ansatz_ops[k]
            th = thetas[k]
            pcur = apply_p(cur, px, pz)
            grads[k] = 2.0 * float(np.real(np.vdot(back, -1j * pcur)))
            cur = math.cos(th) * cur + 1j * math.sin(th) * pcur
            back = math.cos(th) * back + 1j * math.sin(th) * apply_p(back, px, pz)
        return e, grads

    st_cur = sv0.copy()
    e_cur = float(np.real(np.vdot(st_cur, apply_H(st_cur))))
    for _ in range(max_layers):
        hst = apply_H(st_cur)
        best_g, best_op = 0.0, None
        for op in pool:
            g = abs(2.0 * float(np.imag(np.vdot(hst, apply_p(st_cur, op[0], op[1])))))
            if g > best_g + 1e-12:
                best_g, best_op = g, op
        if best_op is None or best_g < 1e-6:
            break
        ansatz_ops.append(best_op)
        res = minimize(cost_and_grad, np.array(params + [0.0]), method="BFGS", jac=True, options={"gtol": 1e-7, "maxiter": 150})
        params = list(res.x)
        st_cur = eval_sv(params)
        e_cur = float(res.fun)
        if abs(e_cur - e_casci) < 0.0016:
            break

    return qc_hf, ansatz_ops, params, hf_cz, len(ansatz_ops), float((e_cur - e_casci) * 1000.0)


def _build_pauli_exp_circuit(qc_base, ops_and_angles, n: int, dist_matrix=None) -> QuantumCircuit:
    qc = qc_base.copy()
    for (px, pz), angle in ops_and_angles:
        active = [(q, (px >> q) & 1, (pz >> q) & 1) for q in range(n) if ((px >> q) & 1) or ((pz >> q) & 1)]
        if not active:
            continue
        for q, xb, zb in active:
            if xb == 1 and zb == 0:
                qc.h(q)
            elif xb == 1 and zb == 1:
                qc.sdg(q)
                qc.h(q)
        if dist_matrix is not None and len(active) > 1:
            cnot_pairs, root = _mst_cnot_edges([q for q, _, _ in active], dist_matrix)
            for c, t in cnot_pairs:
                qc.cx(c, t)
            qc.rz(2.0 * angle, root)
            for c, t in reversed(cnot_pairs):
                qc.cx(c, t)
        else:
            for i in range(len(active) - 1):
                qc.cx(active[i][0], active[i + 1][0])
            qc.rz(2.0 * angle, active[-1][0])
            for i in range(len(active) - 2, -1, -1):
                qc.cx(active[i][0], active[i + 1][0])
        for q, xb, zb in active:
            if xb == 1 and zb == 0:
                qc.h(q)
            elif xb == 1 and zb == 1:
                qc.h(q)
                qc.s(q)
    return qc


def run_routed_qdrift_30traj(
    mp_obj: FermionMapping,
    fham: FermionHamiltonian,
    sub_cm: CouplingMap,
    sub_edges: List[Tuple[int, int]],
    sim: AerSimulator,
    n_steps: int = 20,
    evo_t: float = 0.3,
    n_trajectories: int = 30,
) -> Dict:
    """30-trajectory routed heavy-hex qDRIFT using 100% SYMMETRIC 3-candidate pool for EVERY method."""
    n = fham.n_qubits
    qham = mp_obj.map_hamiltonian(fham)
    non_id = [(k, v) for k, v in qham.items() if k != (0, 0)]
    abs_c = np.array([abs(v) for _, v in non_id], dtype=np.float64)
    lam = float(np.sum(abs_c))
    probs = abs_c / lam
    tau = lam * evo_t / float(n_steps)
    err_scale = 2.0 * (lam * evo_t) ** 2 / float(n_steps)

    qc_init = hf_state_circuit(mp_obj, fham.nelec)
    fixed_layout = list(range(n))
    dist_mat = _pairwise_graph_distances(n, sub_edges, fixed_layout)

    routed_czs, routed_deps, fids = [], [], []
    for t_i in range(n_trajectories):
        rng = np.random.default_rng(1000 + t_i)
        chosen = rng.choice(len(non_id), size=n_steps, p=probs)
        ops_angles = [(non_id[int(idx)][0], (1.0 if non_id[int(idx)][1] >= 0 else -1.0) * tau) for idx in chosen]

        # 100% symmetric 3-candidate pool for EVERY method: (lin, free), (mst, free), (mst, fixed_subgraph_order)
        qc_lin = _build_pauli_exp_circuit(qc_init, ops_angles, n, dist_matrix=None)
        qc_mst = _build_pauli_exp_circuit(qc_init, ops_angles, n, dist_matrix=dist_mat)
        candidates = [(qc_lin, None), (qc_mst, None), (qc_mst, fixed_layout)]

        best_tqc = None
        for qcand, ilay in candidates:
            for ts in (42, 43):
                cand = transpile(
                    qcand,
                    coupling_map=sub_cm,
                    initial_layout=ilay,
                    basis_gates=["cz", "rz", "sx", "x"],
                    optimization_level=3,
                    seed_transpiler=ts,
                )
                if best_tqc is None or (cand.count_ops().get("cz", 0), cand.depth()) < (best_tqc.count_ops().get("cz", 0), best_tqc.depth()):
                    best_tqc = cand
        assert best_tqc is not None
        routed_czs.append(int(best_tqc.count_ops().get("cz", 0)))
        routed_deps.append(int(best_tqc.depth()))

        sv_ideal = np.asarray(Statevector.from_instruction(best_tqc).data, dtype=np.complex128)
        qc_noisy = add_idle_ticks_and_fold_cz(best_tqc, 1)
        qc_noisy.save_density_matrix()
        rho_noisy = np.asarray(sim.run(qc_noisy).result().data(0)["density_matrix"])
        fid = float(np.real(np.vdot(sv_ideal, rho_noisy @ sv_ideal)))
        fids.append(round(fid, 6))

    arr_f = np.array(fids, dtype=np.float64)
    se = float(np.std(arr_f, ddof=1) / math.sqrt(n_trajectories))
    ci95_half = float(student_t.ppf(0.975, df=n_trajectories - 1) * se)
    return {
        "metric_definition": "sampled_circuit_implementation_fidelity_<psi_sampled|rho_noisy|psi_sampled>",
        "n_trajectories": n_trajectories,
        "n_steps": n_steps,
        "evo_t": evo_t,
        "qdrift_lambda_t": round(lam * evo_t, 4),
        "qdrift_error_scale_2lam2t2_over_N": round(err_scale, 4),
        "initial_state": "common_fermionic_ref_determinant",
        "routed_cz_mean": round(float(np.mean(routed_czs)), 1),
        "routed_cz_std": round(float(np.std(routed_czs, ddof=1)), 1),
        "routed_depth_mean": round(float(np.mean(routed_deps)), 1),
        "routed_depth_std": round(float(np.std(routed_deps, ddof=1)), 1),
        "noisy_state_fidelity_mean": round(float(np.mean(arr_f)), 5),
        "noisy_state_fidelity_std": round(float(np.std(arr_f, ddof=1)), 5),
        "noisy_state_fidelity_ci95": [round(float(np.mean(arr_f) - ci95_half), 5), round(float(np.mean(arr_f) + ci95_half), 5)],
        "per_trajectory_fidelities": fids,
        "per_trajectory_czs": routed_czs,
    }


def _route_vqe(qc_hf, ansatz_ops, params, sub_cm, sub_edges, qham, n, e_casci, ideal_err_mHa, sim, p_ro, hf_cz, n_layers):
    ops_angles = list(zip(ansatz_ops, params))
    fixed_layout = list(range(n))
    dist_mat = _pairwise_graph_distances(n, sub_edges, fixed_layout)
    qc_lin = _build_pauli_exp_circuit(qc_hf, ops_angles, n, dist_matrix=None)
    qc_mst = _build_pauli_exp_circuit(qc_hf, ops_angles, n, dist_matrix=dist_mat)
    tqc_log = transpile(qc_lin, basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=42)
    log_cz = int(tqc_log.count_ops().get("cz", 0))

    # 100% symmetric 3-candidate pool for EVERY method
    candidates = [(qc_lin, None), (qc_mst, None), (qc_mst, fixed_layout)]
    best_tqc = None
    for qcand, ilay in candidates:
        for sd in (42, 43, 44):
            cand = transpile(
                qcand,
                coupling_map=sub_cm,
                initial_layout=ilay,
                basis_gates=["cz", "rz", "sx", "x"],
                optimization_level=3,
                seed_transpiler=sd,
            )
            if best_tqc is None or (cand.count_ops().get("cz", 0), cand.depth()) < (best_tqc.count_ops().get("cz", 0), best_tqc.depth()):
                best_tqc = cand
    assert best_tqc is not None
    final_layout = _get_final_logical_to_phys(best_tqc, n)
    routed_cz = int(best_tqc.count_ops().get("cz", 0))
    routed_dep = int(best_tqc.depth())

    sim_ideal = AerSimulator(method="density_matrix", max_parallel_threads=1)
    e_chk_routed = eval_density_matrix_energy(sim_ideal, best_tqc, qham, n, final_layout, p_ro=0.0)
    assert abs((e_chk_routed - e_casci) * 1000.0 - ideal_err_mHa) < 1e-4

    trex_lams, ro_lams = [], []
    for lam_s in (1, 3, 5):
        qc_s = add_idle_ticks_and_fold_cz(best_tqc, lam_s)
        e_tr = eval_density_matrix_energy(sim, qc_s, qham, n, final_layout, p_ro=0.0)
        e_ro = eval_density_matrix_energy(sim, qc_s, qham, n, final_layout, p_ro=p_ro)
        trex_lams.append(round((e_tr - e_casci) * 1000.0, 3))
        ro_lams.append(round((e_ro - e_casci) * 1000.0, 3))

    trex_lin = round(1.5 * trex_lams[0] - 0.5 * trex_lams[1], 3)
    trex_rich = round((15.0 / 8.0) * trex_lams[0] - (10.0 / 8.0) * trex_lams[1] + (3.0 / 8.0) * trex_lams[2], 3)
    ro_rich = round((15.0 / 8.0) * ro_lams[0] - (10.0 / 8.0) * ro_lams[1] + (3.0 / 8.0) * ro_lams[2], 3)
    return {
        "hf_cz": hf_cz,
        "adapt_layers": n_layers,
        "ideal_vqe_err_mHa": round(ideal_err_mHa, 4),
        "logical_cz": log_cz,
        "routed_hh_cz": routed_cz,
        "routed_hh_depth": routed_dep,
        "trex_lam1_3_5_mHa": trex_lams,
        "trex_lin_zne_mHa": trex_lin,
        "trex_rich_zne_mHa": trex_rich,
        "ro_lam1_3_5_mHa": ro_lams,
        "ro_rich_zne_mHa": ro_rich,
    }


def _eval_single_method_worker(args):
    lbl, mp_obj, fham, e_casci, br_nodes, lin_nodes = args
    nm, nparams = build_kingston_noise_model()
    p_ro = nparams["ro_err_median"]
    sim = AerSimulator(method="density_matrix", noise_model=nm, max_parallel_threads=2)
    br_cm, br_edges = induced_subgraph_cm(br_nodes)
    lin_cm, lin_edges = induced_subgraph_cm(lin_nodes)

    n = fham.n_qubits
    qham = mp_obj.map_hamiltonian(fham)
    met = compute_hamiltonian_metrics(qham, compute_qwc=True)

    qc_hf, ansatz_ops, params, hf_cz, n_layers, ideal_err_mHa = run_qubit_adapt_vqe(mp_obj, fham, e_casci)
    vqe_br = _route_vqe(qc_hf, ansatz_ops, params, br_cm, br_edges, qham, n, e_casci, ideal_err_mHa, sim, p_ro, hf_cz, n_layers)
    vqe_lin = _route_vqe(qc_hf, ansatz_ops, params, lin_cm, lin_edges, qham, n, e_casci, ideal_err_mHa, sim, p_ro, hf_cz, n_layers)

    qd_br = run_routed_qdrift_30traj(mp_obj, fham, br_cm, br_edges, sim, n_steps=20, evo_t=0.3, n_trajectories=30)
    qd_lin = run_routed_qdrift_30traj(mp_obj, fham, lin_cm, lin_edges, sim, n_steps=20, evo_t=0.3, n_trajectories=30)

    return lbl, {
        "w_L1": round(met["l1_weighted_pauli_weight"], 4),
        "w_avg": round(met["avg_pauli_weight"], 4),
        "qwc": met["qwc_measurement_groups"],
        "vqe_branched": vqe_br,
        "vqe_linear": vqe_lin,
        "qdrift_branched": qd_br,
        "qdrift_linear": qd_lin,
    }


def _paired_stats(f_a: List[float], f_b: List[float]) -> Dict:
    diffs = np.array(f_a, dtype=np.float64) - np.array(f_b, dtype=np.float64)
    n = len(diffs)
    mean_d = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    lo, hi = mean_d - t_crit * se, mean_d + t_crit * se
    if se < 1e-15:
        p_val = 1.0 if abs(mean_d) < 1e-15 else 0.0
    else:
        p_val = float(2.0 * student_t.sf(abs(mean_d / se), df=n - 1))
    return {
        "delta_fid_mean": round(mean_d, 5),
        "paired_ci95": [round(lo, 5), round(hi, 5)],
        "ci95_excludes_zero": bool(lo > 0.0 or hi < 0.0),
        "p_value_two_sided": float(p_val),
    }


def _holm_bonferroni(pvals: Dict[Tuple, float]) -> Dict[Tuple, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[Tuple, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def run_system_routed_suite(name: str, fham: FermionHamiltonian, e_casci: float, workers: int) -> Dict:
    n = fham.n_qubits
    _, _, br_nodes = build_branched_subgraph_cm(n, start_phys=105)
    lin_nodes = LINEAR_CHAIN_10Q[:n]
    e_hf = jordan_wigner(n).hf_energy_analytic(fham)
    corr_gap_mHa = round((e_hf - e_casci) * 1000.0, 3)

    rsd_best = min(
        [standalone_rsd(fham, alpha_avg=0.35, preserve_comp_hf=True, seed=sd) for sd in range(42, 47)],
        key=lambda m: m.metadata["objective_score"],
    )
    bonsai_mp = run_v3.bonsai_hh_bfs(fham, start_phys=105)
    assert bonsai_mp.metadata["phys_subgraph"] == br_nodes

    hfcs_5 = {sd: HFCSMapper(alpha_avg=0.35, preserve_comp_hf=True, n_rsd_restarts=5, seed=sd).optimize(fham) for sd in (42, 142, 242, 342, 442)}

    methods = [
        ("Jordan-Wigner", jordan_wigner(n)),
        ("JW-Fiedler", jw_fiedler(fham)),
        ("Bravyi-Kitaev", bravyi_kitaev(n)),
        ("JKMN-Sibling", jkmn_ternary_tree(n, sibling_paired=True)),
        ("Bonsai-HH (BFS)", bonsai_mp),
        ("HATT (Official)", hatt_official(fham, weighted=False)),
        ("HATT-Weighted", hatt_official(fham, weighted=True)),
        ("Yu-SA (Unr. 9-Class)", yu_simulated_annealing(fham, preserve_comp_hf=False, seed=42)),
        ("Yu-SA (5-Class)", yu_simulated_annealing(fham, preserve_comp_hf=True, seed=42)),
        ("SA-5Class (L)", yu_simulated_annealing(fham, alpha_avg=0.35, preserve_comp_hf=True, seed=42)),
        ("RSD-5Class (Best-5)", rsd_best),
        ("HFCS (Default)", hfcs_5[42]),
    ]
    extra_hfcs = [(f"__HFCS_seed_{sd}", hfcs_5[sd]) for sd in (142, 242, 342, 442)]

    for lbl, mp_obj in methods + extra_hfcs:
        assert abs(mp_obj.hf_energy_analytic(fham) - e_hf) < 1e-10

    print(f"\n=== 100%-SYMMETRIC ROUTED AER SUITE (12 METHODS + 5 HFCS SEEDS, 30 TRAJS): {name} ({n}q) ===", flush=True)
    tasks = [(lbl, mp_obj, fham, e_casci, br_nodes, lin_nodes) for lbl, mp_obj in methods + extra_hfcs]
    raw_results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for lbl, rec in pool.map(_eval_single_method_worker, tasks):
            raw_results[lbl] = rec

    out_m = {lbl: raw_results[lbl] for lbl, _ in methods}
    for lbl, _ in methods:
        r = out_m[lbl]
        qb, ql, vb, vl = r["qdrift_branched"], r["qdrift_linear"], r["vqe_branched"], r["vqe_linear"]
        print(f"  {lbl:21s} | wL1={r['w_L1']:.2f} | "
              f"qDRIFT Br={qb['noisy_state_fidelity_mean']:.3f}({qb['routed_cz_mean']:5.1f}CZ) "
              f"Lin={ql['noisy_state_fidelity_mean']:.3f}({ql['routed_cz_mean']:5.1f}CZ) | "
              f"VQE Br={vb['trex_rich_zne_mHa']:5.1f}({vb['routed_hh_cz']:3d}CZ) "
              f"Lin={vl['trex_rich_zne_mHa']:5.1f}({vl['routed_hh_cz']:3d}CZ)", flush=True)

    # 5-seed HFCS spread in Aer (both qDRIFT & VQE!)
    hfcs_seed_recs = {42: out_m["HFCS (Default)"]}
    for sd in (142, 242, 342, 442):
        hfcs_seed_recs[sd] = raw_results[f"__HFCS_seed_{sd}"]

    hfcs_5seed_summary = {"seeds": [42, 142, 242, 342, 442], "per_seed": {}}
    for sd in (42, 142, 242, 342, 442):
        r = hfcs_seed_recs[sd]
        hfcs_5seed_summary["per_seed"][str(sd)] = {
            "w_L1": r["w_L1"],
            "qdrift_branched_fid": r["qdrift_branched"]["noisy_state_fidelity_mean"],
            "qdrift_branched_cz": r["qdrift_branched"]["routed_cz_mean"],
            "qdrift_linear_fid": r["qdrift_linear"]["noisy_state_fidelity_mean"],
            "qdrift_linear_cz": r["qdrift_linear"]["routed_cz_mean"],
            "vqe_branched_trex_mHa": r["vqe_branched"]["trex_rich_zne_mHa"],
            "vqe_linear_trex_mHa": r["vqe_linear"]["trex_rich_zne_mHa"],
            "qdrift_branched_per_traj": r["qdrift_branched"]["per_trajectory_fidelities"],
            "qdrift_linear_per_traj": r["qdrift_linear"]["per_trajectory_fidelities"],
        }
    for topo in ("qdrift_branched", "qdrift_linear"):
        vals = [hfcs_seed_recs[sd][topo]["noisy_state_fidelity_mean"] for sd in (42, 142, 242, 342, 442)]
        czs = [hfcs_seed_recs[sd][topo]["routed_cz_mean"] for sd in (42, 142, 242, 342, 442)]
        # Also compute 5-seed mean per-trajectory vector (averaged across 5 HFCS seeds at each trajectory t_i)
        avg_traj = np.mean([hfcs_seed_recs[sd][topo]["per_trajectory_fidelities"] for sd in (42, 142, 242, 342, 442)], axis=0).tolist()
        hfcs_5seed_summary[f"{topo}_fid_mean"] = round(float(np.mean(vals)), 5)
        hfcs_5seed_summary[f"{topo}_fid_std"] = round(float(np.std(vals, ddof=1)), 5)
        hfcs_5seed_summary[f"{topo}_fid_min"] = round(float(min(vals)), 5)
        hfcs_5seed_summary[f"{topo}_fid_max"] = round(float(max(vals)), 5)
        hfcs_5seed_summary[f"{topo}_cz_mean"] = round(float(np.mean(czs)), 1)
        hfcs_5seed_summary[f"{topo}_5seed_avg_per_traj"] = [round(v, 6) for v in avg_traj]
    print(f"  [HFCS 5-seed Aer qDRIFT: Br={hfcs_5seed_summary['qdrift_branched_fid_mean']:.3f} [{hfcs_5seed_summary['qdrift_branched_fid_min']:.3f},{hfcs_5seed_summary['qdrift_branched_fid_max']:.3f}], "
          f"Lin={hfcs_5seed_summary['qdrift_linear_fid_mean']:.3f} [{hfcs_5seed_summary['qdrift_linear_fid_min']:.3f},{hfcs_5seed_summary['qdrift_linear_fid_max']:.3f}]]", flush=True)

    paired_diffs = {}
    for ref_lbl in ("HFCS (Default)", "HFCS (5-Seed Mean)", "HATT-Weighted", "SA-5Class (L)", "RSD-5Class (Best-5)"):
        paired_diffs[ref_lbl] = {}
        for topo in ("qdrift_branched", "qdrift_linear"):
            if ref_lbl == "HFCS (5-Seed Mean)":
                fa = hfcs_5seed_summary[f"{topo}_5seed_avg_per_traj"]
            else:
                fa = out_m[ref_lbl][topo]["per_trajectory_fidelities"]
            paired_diffs[ref_lbl][topo] = {
                lbl: _paired_stats(fa, out_m[lbl][topo]["per_trajectory_fidelities"])
                for lbl in out_m if lbl != ref_lbl
            }

    return {
        "n_qubits": n,
        "phys_subgraph_branched": br_nodes,
        "phys_subgraph_linear": lin_nodes,
        "e_hf_ha": round(e_hf, 8),
        "e_casci_ha": round(e_casci, 8),
        "corr_gap_mHa": corr_gap_mHa,
        "methods": out_m,
        "hfcs_5seed_aer_spread": hfcs_5seed_summary,
        "paired_qdrift_fidelity_diff_ci95": paired_diffs,
    }


def attach_holm_bonferroni(res8: Dict, res10: Dict) -> Dict:
    """Compute exact Holm-Bonferroni adjusted p-values across 32 non-L and 44 all-method comparisons."""
    summary = {}
    for ref_lbl in ("HFCS (Default)", "HFCS (5-Seed Mean)"):
        p_nonL = {}
        p_all = {}
        for sk, res in (("OXA_8q", res8), ("LiH_10q", res10)):
            for topo in ("qdrift_branched", "qdrift_linear"):
                for other, st in res["paired_qdrift_fidelity_diff_ci95"][ref_lbl][topo].items():
                    if other == "HFCS (Default)" and ref_lbl == "HFCS (5-Seed Mean)":
                        continue
                    key = (sk, topo, other)
                    p_all[key] = st["p_value_two_sided"]
                    if other in NON_L_BASELINES:
                        p_nonL[key] = st["p_value_two_sided"]
        adj_nonL = _holm_bonferroni(p_nonL)
        adj_all = _holm_bonferroni(p_all)
        sig_nonL = sum(1 for k, p in adj_nonL.items() if p < 0.05 and (res8 if k[0] == "OXA_8q" else res10)["paired_qdrift_fidelity_diff_ci95"][ref_lbl][k[1]][k[2]]["delta_fid_mean"] > 0)
        sig_all = sum(1 for k, p in adj_all.items() if p < 0.05 and (res8 if k[0] == "OXA_8q" else res10)["paired_qdrift_fidelity_diff_ci95"][ref_lbl][k[1]][k[2]]["delta_fid_mean"] > 0)
        summary[ref_lbl] = {
            "n_nonL_comparisons": len(adj_nonL),
            "nonL_holm_sig_pos": sig_nonL,
            "n_all_comparisons": len(adj_all),
            "all_holm_sig_pos": sig_all,
            "nonL_non_sig": [list(k) + [round(p, 5)] for k, p in adj_nonL.items() if p >= 0.05],
            "all_non_sig": [list(k) + [round(p, 5)] for k, p in adj_all.items() if p >= 0.05],
        }
        # Also annotate individual records
        for sk, res in (("OXA_8q", res8), ("LiH_10q", res10)):
            for topo in ("qdrift_branched", "qdrift_linear"):
                for other, st in res["paired_qdrift_fidelity_diff_ci95"][ref_lbl][topo].items():
                    k = (sk, topo, other)
                    if k in adj_all:
                        st["holm_p_all44"] = round(adj_all[k], 6)
                    if k in adj_nonL:
                        st["holm_p_nonL32"] = round(adj_nonL[k], 6)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run v0.3.3 100%-symmetric 12-method + 5-HFCS-seed Aer VQE + qDRIFT suite.")
    parser.add_argument("--out", type=Path, default=DATA / "reproduced_v3_routed_noise_and_qdrift.json")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    t0 = time.time()
    _, noise_params = build_kingston_noise_model()

    from pyscf import gto, scf, mp, mcscf

    def casci_and_fham(atoms, basis, ncas, nelecas, name):
        mol = gto.M(atom=atoms, basis=basis, verbose=0)
        mf = scf.RHF(mol)
        mf.conv_tol = 1e-10
        mf.kernel()
        pt = mp.MP2(mf).run()
        _, mo = mcscf.addons.make_natural_orbitals(pt)
        mc = mcscf.CASCI(mf, ncas, nelecas)
        mc.mo_coeff = mo
        e_casci = float(mc.kernel()[0])
        fham = run_v3.build_cas_fham(atoms, basis, ncas, nelecas, name, tol=1e-6)
        return fham, e_casci

    oxa_atoms = run_v3.load_oxama_co2_atoms()
    lih_atoms = [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.50))]

    fh8, ec8 = casci_and_fham(oxa_atoms, "sto-3g", 4, 4, "OXA-MA+CO2_8q")
    fh10, ec10 = casci_and_fham(lih_atoms, "6-31g", 5, 4, "LiH_10q")

    res8 = run_system_routed_suite("OXA-MA+CO2_8q", fh8, ec8, workers=args.workers)
    res10 = run_system_routed_suite("LiH_10q", fh10, ec10, workers=args.workers)
    holm_summary = attach_holm_bonferroni(res8, res10)
    print("\n=== HOLM-BONFERRONI SUMMARY ===")
    print(json.dumps(holm_summary, indent=2), flush=True)

    payload = {
        "schema_version": "3.3",
        "elapsed_sec": round(time.time() - t0, 1),
        "routing_protocol": "100% symmetric 3-candidate pool ((lin, free), (mst, free), (mst, fixed)) for ALL 12 methods + all 5 HFCS seeds",
        "noise_source": "ibm_kingston_calibration.json (routed branched & 1D linear heavy-hex subgraphs + idle T1/T2 + residual depol; nominal 1q error)",
        "noise_params": noise_params,
        "holm_bonferroni_summary": holm_summary,
        "OXA_8q": res8,
        "LiH_10q": res10,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nSAVED {args.out} in {payload['elapsed_sec']:.1f} s!", flush=True)


if __name__ == "__main__":
    main()
