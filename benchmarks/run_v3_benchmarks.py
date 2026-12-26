#!/usr/bin/env python3
"""
Comprehensive v0.3.3 Benchmark Suite (8-24 Qubits, 19 Rows, 100% Symmetric 3-Layout Protocol, 15 SABRE Seeds):
  - ZERO Layout/Synthesis Asymmetry (fixes Round 5 C2):
      * EVERY SINGLE ONE of the 19 rows AND all 5 HFCS base seeds evaluates the EXACT SAME
        3 layout+synthesis candidates across 15 independent SABRE seeds (42..56):
          Sequential:    (1) free_sabre_lin, (2) 1d_chain_mst, (3) bfs_ball_mst
          Pauli-Network: (1) free_sabre_pn,  (2) 1d_chain_pn,  (3) bfs_ball_pn
      * ALL 3 candidates' median depth, median CZ, and Q25-Q75 IQRs are archived per cell
        under ``candidates`` so readers can audit every layout option directly.
  - Equal-Budget Comparison (fixes Round 5 M9):
      * Adds ``RSD-5Class (Best-3)`` (seeds 42..44) matching HFCS (Default) wall-clock budget,
        alongside single-seed ``RSD-5Class (Med-5)`` and higher-budget ``RSD-5Class (Best-5)``.
  - Full 5-Base-Seed HFCS Spread for BOTH Algebraic AND Routed Heavy-Hex Metrics (fixes Round 5 C1, M6):
      * Evaluates HFCS (Default) across base seeds (42, 142, 242, 342, 442) on ALL 11 systems
        for w_L1, w_avg, L, runtime, AND symmetric 15-seed routed Depth & CZ.
  - 3-Seed Averaged alpha_avg Sensitivity Sweep (fixes Round 5 M2) under symmetric layouts.
  - Exact Z2 tapering across ALL 19 rows on all 7 systems <= 16q.

By default writes to ``benchmarks/data/reproduced_v3_comprehensive_benchmarks.json``
so archived manuscript JSONs are never overwritten unless ``--out`` is passed.
"""
import argparse
import json
import math
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from pyscf import gto, scf, mp, mcscf, ao2mo
from qiskit import transpile
from qiskit.transpiler import CouplingMap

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
    taper_z2_symmetries,
    hf_entanglement_bits,
    hf_state_circuit,
    trotter_circuit,
    pauli_network_cnot_count,
    hermitian_phase,
    pauli_mul,
    pauli_weight,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

CAL = json.loads((DATA / "ibm_kingston_calibration.json").read_text())
KINGSTON_EDGES: List[Tuple[int, int]] = [(int(u), int(v)) for u, v in CAL["ibm_kingston"]["edges"]]
KINGSTON_CM = CouplingMap(KINGSTON_EDGES)
TRANSPILER_SEEDS = tuple(range(42, 57))  # 15 independent SABRE seeds
LINEAR_CHAIN_24Q = [96, 83, 82, 81, 76, 61, 62, 63, 56, 43, 42, 41, 36, 21, 22, 23, 16, 3, 4, 5, 6, 7, 8, 9]
_EDGE_SET = {(u, v) for u, v in KINGSTON_EDGES} | {(v, u) for u, v in KINGSTON_EDGES}
assert len(set(LINEAR_CHAIN_24Q)) == 24 and all((LINEAR_CHAIN_24Q[i], LINEAR_CHAIN_24Q[i + 1]) in _EDGE_SET for i in range(23))


def _build_heavy_hex_adj() -> Dict[int, List[int]]:
    adj: Dict[int, set] = {}
    for u, v in KINGSTON_EDGES:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    return {k: sorted(v) for k, v in adj.items()}


def _contiguous_hh_subgraph(n: int, start_phys: int = 105) -> List[int]:
    adj = _build_heavy_hex_adj()
    visited = [start_phys]
    q = deque([start_phys])
    while len(visited) < n and q:
        u = q.popleft()
        for v in adj.get(u, []):
            if v not in visited and len(visited) < n:
                visited.append(v)
                q.append(v)
    return visited


def _bfs_tree_leaves(children_map: Dict[int, List[Optional[int]]], root: int = 0):
    leaves = []

    def dfs(u, x, z, depth):
        for b, (bx, bz) in enumerate(((1 << u, 0), (1 << u, 1 << u), (0, 1 << u))):
            nx, nz = x | bx, z | bz
            ch = children_map[u][b]
            if ch is None:
                leaves.append((nx, nz, hermitian_phase(nx, nz), u, b, depth + 1))
            else:
                dfs(ch, nx, nz, depth + 1)

    dfs(root, 0, 0, 0)
    return leaves


def bonsai_hh_bfs(fham: FermionHamiltonian, start_phys: int = 105) -> FermionMapping:
    """Heavy-hex BFS ternary tree (Miller et al. 2023 style) with Hamiltonian-weighted sibling pairing."""
    n = fham.n_qubits
    adj = _build_heavy_hex_adj()
    visited = [start_phys]
    phys_to_local = {start_phys: 0}
    children: Dict[int, List[Optional[int]]] = {i: [None, None, None] for i in range(n)}
    q = deque([start_phys])
    while len(visited) < n and q:
        u_phys = q.popleft()
        u_loc = phys_to_local[u_phys]
        for v_phys in adj.get(u_phys, []):
            if v_phys not in phys_to_local and len(visited) < n:
                slot = next((b for b in range(3) if children[u_loc][b] is None), None)
                if slot is not None:
                    v_loc = len(visited)
                    phys_to_local[v_phys] = v_loc
                    visited.append(v_phys)
                    children[u_loc][slot] = v_loc
                    q.append(v_phys)

    leaves = _bfs_tree_leaves(children, 0)
    node_load = np.zeros(n, dtype=float)
    pair_load = np.zeros((n, n), dtype=float)
    for idxs, coeff in fham.majorana_terms.items():
        if not idxs:
            continue
        w = abs(coeff)
        orbs = sorted(set(m // 2 for m in idxs))
        if len(orbs) == 1:
            continue
        for p in orbs:
            node_load[p] += w
        for i in range(len(orbs)):
            for j in range(i + 1, len(orbs)):
                pair_load[orbs[i], orbs[j]] += w
                pair_load[orbs[j], orbs[i]] += w

    by_parent: Dict[int, List[int]] = {}
    for idx, lf in enumerate(leaves):
        by_parent.setdefault(lf[3], []).append(idx)
    pairs, leftovers = [], []
    for _, idxs in sorted(by_parent.items(), key=lambda kv: (leaves[kv[1][0]][5], kv[0])):
        while len(idxs) >= 2:
            a, b = idxs.pop(0), idxs.pop(0)
            pairs.append((a, b, leaves[a][5] + leaves[b][5]))
        leftovers.extend(idxs)
    leftovers.sort(key=lambda i: (leaves[i][5], i))
    if len(leftovers) % 2 == 1:
        leftovers.pop()
    used = set()
    while len(used) < len(leftovers):
        rem = [i for i in leftovers if i not in used]
        if len(rem) < 2:
            break
        i0 = rem[0]
        best, best_c = rem[1], 10**9
        for i1 in rem[1:]:
            xp, zp, _ = pauli_mul(leaves[i0][0], leaves[i0][1], 0, leaves[i1][0], leaves[i1][1], 0)
            c = pauli_weight(xp, zp) * 10 + leaves[i0][5] + leaves[i1][5]
            if c < best_c:
                best_c, best = c, i1
        pairs.append((i0, best, leaves[i0][5] + leaves[best][5]))
        used.add(i0)
        used.add(best)
    pairs.sort(key=lambda t: t[2])

    orb_order = sorted(range(n), key=lambda p: (-float(node_load[p]), p))
    assigned, avail = {}, list(range(n))
    for step, p in enumerate(orb_order):
        if step == 0:
            assigned[p] = avail.pop(0)
        else:
            best_s, best_sc = avail[0], float("inf")
            for s in avail:
                sc = node_load[p] * pairs[s][2] * 0.5
                for q_o, sq in assigned.items():
                    if pair_load[p, q_o] > 0:
                        la, lb = pairs[s][0], pairs[sq][0]
                        xp, zp, _ = pauli_mul(leaves[la][0], leaves[la][1], 0, leaves[lb][0], leaves[lb][1], 0)
                        sc += pair_load[p, q_o] * pauli_weight(xp, zp)
                if sc < best_sc:
                    best_sc, best_s = sc, s
            avail.remove(best_s)
            assigned[p] = best_s

    gammas = [None] * (2 * n)
    for p, s in assigned.items():
        la, lb, _ = pairs[s]
        gammas[2 * p] = (leaves[la][0], leaves[la][1], leaves[la][2])
        gammas[2 * p + 1] = (leaves[lb][0], leaves[lb][1], leaves[lb][2])
    return FermionMapping("Bonsai-HH (BFS)", n, gammas, metadata={"phys_subgraph": visited})  # type: ignore


def build_cas_fham(atoms, basis: str, ncas: int, nelecas: int, name: str, tol: float = 1e-6) -> FermionHamiltonian:
    mol = gto.M(atom=atoms, basis=basis, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    e_hf = float(mf.kernel())
    pt = mp.MP2(mf).run()
    _, mo = mcscf.addons.make_natural_orbitals(pt)
    mc = mcscf.CASCI(mf, ncas, nelecas)
    mc.mo_coeff = mo
    h1e, ecore = mc.get_h1eff(mo)
    eri = ao2mo.restore(1, mc.get_h2eff(mo), ncas)
    return FermionHamiltonian.from_spatial_integrals(h1e, eri, ecore, nelecas, e_hf_ref=e_hf, name=name, tol=tol)


def load_oxama_co2_atoms():
    lines = (DATA / "oxa_ma_co2_ts.xyz").read_text().strip().splitlines()
    return [(ln.split()[0], tuple(float(x) for x in ln.split()[1:4])) for ln in lines[2:]]


def _qham_key(qham: Dict[Tuple[int, int], float]) -> Tuple:
    return tuple((k[0], k[1], round(v, 9)) for k, v in sorted(qham.items()))


def _transpile_worker(args):
    """Compile one unique (qkey_id, family, layout_tag) candidate across 15 SABRE seeds."""
    qid, family, qham, n, top_k, synthesis, init_layout, layout_tag, mst_edges_layout = args
    use_mst = (mst_edges_layout is not None)
    qc = trotter_circuit(
        None,
        dt=0.1,
        top_k=top_k,
        coupling_edges=KINGSTON_EDGES if use_mst else None,
        initial_layout=mst_edges_layout if use_mst else None,
        synthesis=synthesis,
        qham=qham,
        n_qubits=n,
    )
    czs, deps = [], []
    for sd in TRANSPILER_SEEDS:
        tqc = transpile(
            qc,
            coupling_map=KINGSTON_CM,
            initial_layout=init_layout,
            basis_gates=["cz", "rz", "sx", "x"],
            optimization_level=3,
            seed_transpiler=sd,
        )
        czs.append(int(tqc.count_ops().get("cz", 0)))
        deps.append(int(tqc.depth()))
    return qid, family, layout_tag, czs, deps


def _cand_summary(czs: List[int], deps: List[int]) -> Dict:
    return {
        "cz_med": int(np.median(czs)),
        "cz_q25": int(np.percentile(czs, 25)),
        "cz_q75": int(np.percentile(czs, 75)),
        "dep_med": int(np.median(deps)),
        "dep_q25": int(np.percentile(deps, 25)),
        "dep_q75": int(np.percentile(deps, 75)),
    }


def _select_best_candidate(cand_raw: Dict[str, Tuple[List[int], List[int]]]) -> Dict:
    """Select the candidate layout with lowest (median depth, median CZ) and archive ALL candidates."""
    candidates_archive = {}
    best_tag = None
    best_pair = None
    for tag, (czs, deps) in sorted(cand_raw.items()):
        s = _cand_summary(czs, deps)
        candidates_archive[tag] = s
        pair = (s["dep_med"], s["cz_med"])
        if best_pair is None or pair < best_pair:
            best_pair = pair
            best_tag = tag
    assert best_tag is not None
    b_czs, b_deps = cand_raw[best_tag]
    out = dict(candidates_archive[best_tag])
    out["layout_used"] = best_tag
    out["cz_seeds"] = b_czs
    out["dep_seeds"] = b_deps
    out["candidates"] = candidates_archive
    return out


def l1_weight_histogram(qham: Dict[Tuple[int, int], float]) -> Dict[str, float]:
    non_id = [(pauli_weight(x, z), abs(v)) for (x, z), v in qham.items() if not (x == 0 and z == 0)]
    tot = sum(c for _, c in non_id)
    return {
        "w1": round(sum(c for w, c in non_id if w == 1) / tot * 100.0, 4),
        "w2": round(sum(c for w, c in non_id if w == 2) / tot * 100.0, 4),
        "w3_4": round(sum(c for w, c in non_id if 3 <= w <= 4) / tot * 100.0, 4),
        "w5_6": round(sum(c for w, c in non_id if 5 <= w <= 6) / tot * 100.0, 4),
        "w7_plus": round(sum(c for w, c in non_id if w >= 7) / tot * 100.0, 4),
    }


def _run_symmetric_routing_batch(
    pool: ProcessPoolExecutor,
    qham_entries: Dict[str, Dict[Tuple[int, int], float]],
    n: int,
    top_k_val: Optional[int],
) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """Run IDENTICAL 3-layout protocol (free_sabre, 1d_chain, bfs_ball) for ALL entries with qham deduplication."""
    lin_chain = LINEAR_CHAIN_24Q[:n]
    bfs_ball = _contiguous_hh_subgraph(n, 105)

    # Deduplicate identical Pauli Hamiltonians before transpilation
    key_to_qid: Dict[Tuple, int] = {}
    label_to_qid: Dict[str, int] = {}
    unique_qhams: Dict[int, Dict[Tuple[int, int], float]] = {}
    for lbl, qh in qham_entries.items():
        qk = _qham_key(qh)
        if qk not in key_to_qid:
            qid = len(unique_qhams)
            key_to_qid[qk] = qid
            unique_qhams[qid] = qh
        label_to_qid[lbl] = key_to_qid[qk]

    tasks = []
    for qid, qh in unique_qhams.items():
        # Symmetric 3-candidate Sequential pool for EVERY row
        tasks.append((qid, "seq", qh, n, top_k_val, "linear", None, "free_sabre", None))
        tasks.append((qid, "seq", qh, n, top_k_val, "mst", lin_chain, "1d_chain_mst", lin_chain))
        tasks.append((qid, "seq", qh, n, top_k_val, "mst", bfs_ball, "bfs_ball_mst", bfs_ball))
        # Symmetric 3-candidate Pauli-Network pool for EVERY row
        tasks.append((qid, "pn", qh, n, top_k_val, "pauli_network", None, "free_sabre", None))
        tasks.append((qid, "pn", qh, n, top_k_val, "pauli_network", lin_chain, "1d_chain_pn", None))
        tasks.append((qid, "pn", qh, n, top_k_val, "pauli_network", bfs_ball, "bfs_ball_pn", None))

    raw_seq: Dict[int, Dict[str, Tuple[List[int], List[int]]]] = {qid: {} for qid in unique_qhams}
    raw_pn: Dict[int, Dict[str, Tuple[List[int], List[int]]]] = {qid: {} for qid in unique_qhams}
    for qid, fam, ltag, czs, deps in pool.map(_transpile_worker, tasks):
        if fam == "seq":
            raw_seq[qid][ltag] = (czs, deps)
        else:
            raw_pn[qid][ltag] = (czs, deps)

    sel_seq = {qid: _select_best_candidate(raw_seq[qid]) for qid in unique_qhams}
    sel_pn = {qid: _select_best_candidate(raw_pn[qid]) for qid in unique_qhams}

    out_seq = {lbl: sel_seq[qid] for lbl, qid in label_to_qid.items()}
    out_pn = {lbl: sel_pn[qid] for lbl, qid in label_to_qid.items()}
    return out_seq, out_pn


def main():
    parser = argparse.ArgumentParser(description="Run comprehensive v0.3.3 19-row, 100%-symmetric 3-layout, 15-seed benchmarks.")
    parser.add_argument("--out", type=Path, default=DATA / "reproduced_v3_comprehensive_benchmarks.json")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    t0 = time.time()

    ang_w = math.radians(104.5 / 2.0)
    r_oh = 1.80
    h2o_atoms = [("O", (0.0, 0.0, 0.0)), ("H", (r_oh * math.sin(ang_w), 0.0, r_oh * math.cos(ang_w))), ("H", (-r_oh * math.sin(ang_w), 0.0, r_oh * math.cos(ang_w)))]
    ang_c = math.radians(135.0 / 2.0)
    r_co = 1.28
    co2_atoms = [("C", (0.0, 0.0, 0.0)), ("O", (r_co * math.sin(ang_c), 0.0, r_co * math.cos(ang_c))), ("O", (-r_co * math.sin(ang_c), 0.0, r_co * math.cos(ang_c)))]
    n2_atoms = [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 2.00))]
    lih_atoms = [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.50))]
    oxa_atoms = load_oxama_co2_atoms()

    specs = [
        ("OXA-MA+CO2_8q",   oxa_atoms, "sto-3g", 4,  4, 1e-6, "OXA-MA+CO2 complex (MMFF94s)"),
        ("LiH_10q",         lih_atoms, "6-31g",  5,  4, 1e-6, "R(Li-H)=2.50 A"),
        ("H2O_12q",         h2o_atoms, "6-31g",  6,  6, 1e-6, "r(O-H)=1.80 A, 104.5 deg"),
        ("N2_12q",          n2_atoms,  "sto-3g", 6,  6, 1e-6, "R(N-N)=2.00 A"),
        ("CO2_12q",         co2_atoms, "6-31g",  6,  6, 1e-6, "r(C-O)=1.28 A, 135.0 deg"),
        ("OXA-MA+CO2_12q",  oxa_atoms, "sto-3g", 6,  6, 1e-6, "OXA-MA+CO2 complex (MMFF94s)"),
        ("H2O_16q",         h2o_atoms, "6-31g*", 8,  8, 1e-6, "r(O-H)=1.80 A, 104.5 deg"),
        ("N2_20q",          n2_atoms,  "6-31g", 10, 10, 1e-5, "R(N-N)=2.00 A"),
        ("OXA-MA+CO2_20q",  oxa_atoms, "sto-3g",10, 10, 5e-5, "OXA-MA+CO2 complex (MMFF94s)"),
        ("H2O_24q",         h2o_atoms, "6-31g*",12,  8, 1e-5, "r(O-H)=1.80 A, 104.5 deg"),
        ("N2_24q",          n2_atoms,  "6-31g", 12, 10, 1e-5, "R(N-N)=2.00 A"),
    ]

    fhams: Dict[str, FermionHamiltonian] = {}
    for name, atoms, basis, ncas, nelecas, tol, _ in specs:
        fhams[name] = build_cas_fham(atoms, basis, ncas, nelecas, name, tol=tol)

    print("=== PHASE 1: 3-SEED AVERAGED ALPHA SENSITIVITY SWEEP (4 SYSTEMS, SYMMETRIC 3-LAYOUT) ===", flush=True)
    alpha_grid = [0.0, 0.1, 0.25, 0.35, 0.5, 1.0]
    sweep_names = ["OXA-MA+CO2_8q", "LiH_10q", "H2O_12q", "N2_12q"]
    sweep_seeds = (42, 142, 242)
    alpha_sweep: Dict[str, Dict] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for a_val in alpha_grid:
            per_mol: Dict[str, Dict] = {}
            for dname in sweep_names:
                fh = fhams[dname]
                seed_qhams = {}
                seed_mets = []
                for sd in sweep_seeds:
                    mp = HFCSMapper(alpha_avg=a_val, preserve_comp_hf=True, n_rsd_restarts=5, seed=sd).optimize(fh)
                    qh = mp.map_hamiltonian(fh)
                    seed_qhams[f"s{sd}"] = qh
                    met = compute_hamiltonian_metrics(qh, compute_qwc=True)
                    seed_mets.append((sd, met, pauli_network_cnot_count(qh)))
                seq_res, pn_res = _run_symmetric_routing_batch(pool, seed_qhams, fh.n_qubits, None)
                per_mol[dname] = {
                    "w_L1": round(float(np.mean([m["l1_weighted_pauli_weight"] for _, m, _ in seed_mets])), 4),
                    "w_avg": round(float(np.mean([m["avg_pauli_weight"] for _, m, _ in seed_mets])), 4),
                    "qwc": round(float(np.mean([m["qwc_measurement_groups"] for _, m, _ in seed_mets])), 1),
                    "pn_cnot": round(float(np.mean([p for _, _, p in seed_mets])), 1),
                    "hh_seq_dep_med": round(float(np.mean([seq_res[f"s{sd}"]["dep_med"] for sd in sweep_seeds])), 1),
                    "hh_seq_cz_med": round(float(np.mean([seq_res[f"s{sd}"]["cz_med"] for sd in sweep_seeds])), 1),
                    "hh_pn_dep_med": round(float(np.mean([pn_res[f"s{sd}"]["dep_med"] for sd in sweep_seeds])), 1),
                    "hh_pn_cz_med": round(float(np.mean([pn_res[f"s{sd}"]["cz_med"] for sd in sweep_seeds])), 1),
                }
            alpha_sweep[str(a_val)] = {
                "seeds": list(sweep_seeds),
                "per_molecule": per_mol,
                "gmean_wL1": round(float(np.exp(np.mean([math.log(v["w_L1"]) for v in per_mol.values()]))), 4),
                "gmean_wavg": round(float(np.exp(np.mean([math.log(v["w_avg"]) for v in per_mol.values()]))), 4),
                "gmean_qwc": round(float(np.exp(np.mean([math.log(v["qwc"]) for v in per_mol.values()]))), 2),
                "gmean_seq_depth": round(float(np.exp(np.mean([math.log(v["hh_seq_dep_med"]) for v in per_mol.values()]))), 1),
                "gmean_seq_cz": round(float(np.exp(np.mean([math.log(v["hh_seq_cz_med"]) for v in per_mol.values()]))), 1),
                "gmean_pn_depth": round(float(np.exp(np.mean([math.log(v["hh_pn_dep_med"]) for v in per_mol.values()]))), 1),
                "gmean_pn_cz": round(float(np.exp(np.mean([math.log(v["hh_pn_cz_med"]) for v in per_mol.values()]))), 1),
            }
            s = alpha_sweep[str(a_val)]
            print(f"  alpha={a_val:<4} | wL1={s['gmean_wL1']:.4f} | wAvg={s['gmean_wavg']:.4f} | QWC={s['gmean_qwc']:.1f} | Seq={s['gmean_seq_depth']:.0f}({s['gmean_seq_cz']:.0f}CZ) | PN={s['gmean_pn_depth']:.0f}({s['gmean_pn_cz']:.0f}CZ)", flush=True)

    CHOSEN_ALPHA = 0.35

    print("\n=== PHASE 2: FULL 11-SYSTEM BENCHMARK (19 ROWS + 5 HFCS SEEDS, 100% SYMMETRIC 3-LAYOUT, 15 SEEDS) ===", flush=True)
    all_rows = []
    h2o_12q_hist = {}

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, atoms, basis, ncas, nelecas, tol, geom_desc in specs:
            fham = fhams[name]
            n = fham.n_qubits
            jw_mp = jordan_wigner(n)
            e_hf_ref = jw_mp.hf_energy_analytic(fham)
            jw_qham = jw_mp.map_hamiltonian(fham)
            jw_met = compute_hamiltonian_metrics(jw_qham, compute_qwc=False)
            m_count = jw_met["n_pauli_terms"]
            diag_l1_frac = jw_met["pure_z_l1_fraction"]
            print(f"\n--- {name} ({n}q, M={m_count}, diag_L1={diag_l1_frac*100:.1f}%) ---", flush=True)

            # Standalone RSD-5Class: record exact 1-seed, 3-seed (equal-budget!), and 5-seed runtimes!
            rsd_runs = []
            rsd_times = []
            for r_sd in range(42, 47):
                t_r = time.time()
                rmp = standalone_rsd(fham, alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, seed=r_sd)
                rsd_times.append(time.time() - t_r)
                rsd_runs.append((rmp.metadata["objective_score"], r_sd, rmp))
            dt_rsd_1 = round(float(np.mean(rsd_times)), 3)
            dt_rsd_3 = round(float(sum(rsd_times[:3])), 3)
            dt_rsd_5 = round(float(sum(rsd_times)), 3)
            rsd_best3_mp = min(rsd_runs[:3], key=lambda t: t[0])[2]
            rsd_sorted = sorted(rsd_runs, key=lambda t: t[0])
            rsd_best5_mp = rsd_sorted[0][2]
            rsd_med5_mp = rsd_sorted[2][2]

            # 5-base-seed HFCS (Default) (seeds 42, 142, 242, 342, 442)
            hfcs_seed_records = []
            hfcs_seed_qhams: Dict[str, Dict[Tuple[int, int], float]] = {}
            hfcs_default_mp = None
            hfcs_default_dt = 0.0
            for b_sd in (42, 142, 242, 342, 442):
                ts_h = time.time()
                hmp = HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, n_rsd_restarts=5, seed=b_sd).optimize(fham)
                dth = round(time.time() - ts_h, 3)
                hqh = hmp.map_hamiltonian(fham)
                hfcs_seed_qhams[f"__hfcs_seed_{b_sd}"] = hqh
                hm = compute_hamiltonian_metrics(hqh, compute_qwc=False)
                hfcs_seed_records.append({
                    "seed": b_sd,
                    "w_L1": round(hm["l1_weighted_pauli_weight"], 4),
                    "w_avg": round(hm["avg_pauli_weight"], 4),
                    "L": round(hm["l1_weighted_pauli_weight"] + CHOSEN_ALPHA * hm["avg_pauli_weight"], 4),
                    "time_sec": dth,
                })
                if b_sd == 42:
                    hfcs_default_mp = hmp
                    hfcs_default_dt = dth

            method_objs: List[Tuple[str, FermionMapping, float]] = []
            for lbl, fn in [
                ("Jordan-Wigner", lambda: jordan_wigner(n)),
                ("JW-Fiedler", lambda: jw_fiedler(fham)),
                ("Bravyi-Kitaev", lambda: bravyi_kitaev(n)),
                ("JKMN-Balanced", lambda: jkmn_ternary_tree(n, sibling_paired=False)),
                ("JKMN-Sibling", lambda: jkmn_ternary_tree(n, sibling_paired=True)),
                ("Bonsai-HH (BFS)", lambda: bonsai_hh_bfs(fham)),
                ("HATT (Official)", lambda: hatt_official(fham, weighted=False)),
                ("HATT-Weighted", lambda: hatt_official(fham, weighted=True)),
                ("Yu-SA (Unr. 9-Class)", lambda: yu_simulated_annealing(fham, preserve_comp_hf=False, seed=42)),
                ("Yu-SA (5-Class)", lambda: yu_simulated_annealing(fham, preserve_comp_hf=True, seed=42)),
                ("SA-5Class (L)", lambda: yu_simulated_annealing(fham, alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, seed=42)),
                ("RSD-5Class (Med-5)", lambda: rsd_med5_mp),
                ("RSD-5Class (Best-3)", lambda: rsd_best3_mp),
                ("RSD-5Class (Best-5)", lambda: rsd_best5_mp),
                ("HFCS (Greedy-Only)", lambda: HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, n_rsd_restarts=0, seed=42).optimize(fham)),
                ("HFCS (No-S_CNOT)", lambda: HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, allow_s_cnot=False, n_rsd_restarts=5, seed=42).optimize(fham)),
                ("HFCS (Span-2 Local)", lambda: HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=True, local_clifford_span=2, n_rsd_restarts=0, seed=42).optimize(fham)),
                ("HFCS (Default)", lambda: hfcs_default_mp),
                ("HFCS (Unr. 9-Class)", lambda: HFCSMapper(alpha_avg=CHOSEN_ALPHA, preserve_comp_hf=False, n_rsd_restarts=5, seed=42).optimize(fham)),
            ]:
                ts = time.time()
                mp_obj = fn()
                if lbl == "RSD-5Class (Med-5)":
                    dt_opt = dt_rsd_1
                elif lbl == "RSD-5Class (Best-3)":
                    dt_opt = dt_rsd_3
                elif lbl == "RSD-5Class (Best-5)":
                    dt_opt = dt_rsd_5
                elif lbl == "HFCS (Default)":
                    dt_opt = hfcs_default_dt
                else:
                    dt_opt = round(time.time() - ts, 3)
                e_chk = mp_obj.hf_energy_analytic(fham)
                assert abs(e_chk - e_hf_ref) < 1e-10, f"HF mismatch on {name} {lbl}"
                method_objs.append((lbl, mp_obj, dt_opt))

            qham_map: Dict[str, Dict[Tuple[int, int], float]] = {}
            methods_out: Dict[str, Dict] = {}

            for lbl, mp_obj, dt_opt in method_objs:
                qh = mp_obj.map_hamiltonian(fham)
                qham_map[lbl] = qh
                met = compute_hamiltonian_metrics(qh, compute_qwc=True)
                pn_cnot = pauli_network_cnot_count(qh)
                ent = hf_entanglement_bits(mp_obj)
                qc_hf = transpile(hf_state_circuit(mp_obj, fham.nelec), basis_gates=["cz", "rz", "sx", "x"], optimization_level=3, seed_transpiler=42)
                hf_cz = int(qc_hf.count_ops().get("cz", 0))
                obj_L = met["l1_weighted_pauli_weight"] + CHOSEN_ALPHA * met["avg_pauli_weight"]

                if name == "H2O_12q" and lbl in ("Bravyi-Kitaev", "Jordan-Wigner", "HATT (Official)", "HATT-Weighted", "HFCS (Default)"):
                    h2o_12q_hist[lbl] = l1_weight_histogram(qh)

                rec = {
                    **met,
                    "pauli_network_cnots": pn_cnot,
                    "objective_L": float(obj_L),
                    "hf_comp_basis": bool(ent.is_computational_basis),
                    "hf_product": bool(ent.is_product_state),
                    "hf_ent_bits": int(ent.sum_single_qubit_entropies_bits),
                    "hf_prep_cz": hf_cz,
                    "opt_time_sec": dt_opt,
                    "metadata": mp_obj.metadata,
                }
                if n <= 16:
                    tap = taper_z2_symmetries(mp_obj, fham)
                    t_met = compute_hamiltonian_metrics(tap.tapered_qham, compute_qwc=True)
                    rec["z2_tapering"] = {
                        "n_qubits_tapered": tap.n_qubits_tapered,
                        "n_tapered": tap.n_tapered,
                        "w_L1": round(t_met["l1_weighted_pauli_weight"], 4),
                        "w_avg": round(t_met["avg_pauli_weight"], 4),
                        "qwc": t_met["qwc_measurement_groups"],
                        "trotter_cnots": t_met["trotter_1st_order_cnots"],
                        "pn_cnots": pauli_network_cnot_count(tap.tapered_qham),
                    }
                methods_out[lbl] = rec

            # Combine all 19 rows + all 5 HFCS seeds for 100%-SYMMETRIC 3-layout routing!
            all_qham_entries = dict(qham_map)
            all_qham_entries.update(hfcs_seed_qhams)

            is_full = (m_count <= 1800)
            if is_full:
                seq_all, pn_all = _run_symmetric_routing_batch(pool, all_qham_entries, n, None)
                for lbl in methods_out:
                    methods_out[lbl]["hh_full_seq"] = seq_all[lbl]
                    methods_out[lbl]["hh_full_pn"] = pn_all[lbl]
                for rec_s in hfcs_seed_records:
                    sk = f"__hfcs_seed_{rec_s['seed']}"
                    rec_s["hh_full_seq_dep"] = seq_all[sk]["dep_med"]
                    rec_s["hh_full_seq_cz"] = seq_all[sk]["cz_med"]
                    rec_s["hh_full_seq_layout"] = seq_all[sk]["layout_used"]
                    rec_s["hh_full_pn_dep"] = pn_all[sk]["dep_med"]
                    rec_s["hh_full_pn_cz"] = pn_all[sk]["cz_med"]
            else:
                seq6, pn6 = _run_symmetric_routing_batch(pool, all_qham_entries, n, 600)
                seq2, pn2 = _run_symmetric_routing_batch(pool, all_qham_entries, n, 200)
                for lbl in methods_out:
                    methods_out[lbl]["hh_top600_seq"] = seq6[lbl]
                    methods_out[lbl]["hh_top600_pn"] = pn6[lbl]
                    methods_out[lbl]["hh_top200_seq"] = seq2[lbl]
                    methods_out[lbl]["hh_top200_pn"] = pn2[lbl]
                for rec_s in hfcs_seed_records:
                    sk = f"__hfcs_seed_{rec_s['seed']}"
                    rec_s["hh_top600_seq_dep"] = seq6[sk]["dep_med"]
                    rec_s["hh_top600_seq_cz"] = seq6[sk]["cz_med"]
                    rec_s["hh_top600_seq_layout"] = seq6[sk]["layout_used"]
                    rec_s["hh_top600_pn_dep"] = pn6[sk]["dep_med"]
                    rec_s["hh_top600_pn_cz"] = pn6[sk]["cz_med"]
                    rec_s["hh_top200_seq_dep"] = seq2[sk]["dep_med"]
                    rec_s["hh_top200_seq_cz"] = seq2[sk]["cz_med"]

            hfcs_5seed_spread = {
                "seeds": [42, 142, 242, 342, 442],
                "w_L1_mean": round(float(np.mean([x["w_L1"] for x in hfcs_seed_records])), 4),
                "w_L1_std": round(float(np.std([x["w_L1"] for x in hfcs_seed_records], ddof=1)), 4),
                "w_L1_min": min(x["w_L1"] for x in hfcs_seed_records),
                "w_L1_max": max(x["w_L1"] for x in hfcs_seed_records),
                "L_mean": round(float(np.mean([x["L"] for x in hfcs_seed_records])), 4),
                "L_std": round(float(np.std([x["L"] for x in hfcs_seed_records], ddof=1)), 4),
                "L_min": min(x["L"] for x in hfcs_seed_records),
                "L_max": max(x["L"] for x in hfcs_seed_records),
                "time_max_sec": max(x["time_sec"] for x in hfcs_seed_records),
                "runs": hfcs_seed_records,
            }
            if is_full:
                hfcs_5seed_spread["hh_full_seq_dep_mean"] = round(float(np.mean([x["hh_full_seq_dep"] for x in hfcs_seed_records])), 1)
                hfcs_5seed_spread["hh_full_seq_cz_mean"] = round(float(np.mean([x["hh_full_seq_cz"] for x in hfcs_seed_records])), 1)
                hfcs_5seed_spread["hh_full_pn_dep_mean"] = round(float(np.mean([x["hh_full_pn_dep"] for x in hfcs_seed_records])), 1)
                hfcs_5seed_spread["hh_full_pn_cz_mean"] = round(float(np.mean([x["hh_full_pn_cz"] for x in hfcs_seed_records])), 1)
            else:
                hfcs_5seed_spread["hh_top600_seq_dep_mean"] = round(float(np.mean([x["hh_top600_seq_dep"] for x in hfcs_seed_records])), 1)
                hfcs_5seed_spread["hh_top600_seq_cz_mean"] = round(float(np.mean([x["hh_top600_seq_cz"] for x in hfcs_seed_records])), 1)
                hfcs_5seed_spread["hh_top600_pn_dep_mean"] = round(float(np.mean([x["hh_top600_pn_dep"] for x in hfcs_seed_records])), 1)
                hfcs_5seed_spread["hh_top600_pn_cz_mean"] = round(float(np.mean([x["hh_top600_pn_cz"] for x in hfcs_seed_records])), 1)
                hfcs_5seed_spread["hh_top200_seq_dep_mean"] = round(float(np.mean([x["hh_top200_seq_dep"] for x in hfcs_seed_records])), 1)
                hfcs_5seed_spread["hh_top200_seq_cz_mean"] = round(float(np.mean([x["hh_top200_seq_cz"] for x in hfcs_seed_records])), 1)

            for lbl in ["JW-Fiedler", "Bravyi-Kitaev", "Bonsai-HH (BFS)", "HATT-Weighted", "SA-5Class (L)", "RSD-5Class (Best-3)", "RSD-5Class (Best-5)", "HFCS (Span-2 Local)", "HFCS (Default)"]:
                m = methods_out[lbl]
                if is_full:
                    s, p = m["hh_full_seq"], m["hh_full_pn"]
                    hw = f"Seq={s['dep_med']:5d}({s['cz_med']:5d}CZ,{s['layout_used'][:6]}) PN={p['dep_med']:5d}({p['cz_med']:5d}CZ)"
                else:
                    s, p = m["hh_top600_seq"], m["hh_top600_pn"]
                    hw = f"T600_Seq={s['dep_med']:5d}({s['cz_med']:5d}CZ,{s['layout_used'][:6]}) T600_PN={p['dep_med']:5d}({p['cz_med']:5d}CZ)"
                print(f"  {lbl:20s} | wL1={m['l1_weighted_pauli_weight']:.3f} | L={m['objective_L']:.3f} | {hw} | t={m['opt_time_sec']:.2f}s", flush=True)
            print(f"  [HFCS 5-seed: wL1={hfcs_5seed_spread['w_L1_mean']:.3f}+/-{hfcs_5seed_spread['w_L1_std']:.3f}, t_max={hfcs_5seed_spread['time_max_sec']:.2f}s]", flush=True)

            all_rows.append({
                "molecule": name,
                "n_qubits": n,
                "ncas": ncas,
                "nelecas": nelecas,
                "basis": basis,
                "tol": tol,
                "geometry": geom_desc,
                "n_pauli_terms": m_count,
                "jw_diagonal_l1_fraction": round(diag_l1_frac, 6),
                "e_hf_ref_ha": round(e_hf_ref, 10),
                "full_hh_transpiled": is_full,
                "hfcs_5seed_spread": hfcs_5seed_spread,
                "methods": methods_out,
            })

    payload = {
        "schema_version": "3.3",
        "elapsed_sec": round(time.time() - t0, 1),
        "chosen_alpha_avg": CHOSEN_ALPHA,
        "transpiler_seeds": list(TRANSPILER_SEEDS),
        "n_sabre_seeds": len(TRANSPILER_SEEDS),
        "linear_chain_24q": LINEAR_CHAIN_24Q,
        "routing_protocol": "100% symmetric 3-candidate pool (free_sabre, 1d_chain, bfs_ball) for ALL 19 rows and all 5 HFCS seeds",
        "alpha_sensitivity_sweep": alpha_sweep,
        "h2o_12q_weight_histograms_pct": h2o_12q_hist,
        "benchmarks": all_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nSAVED {args.out} in {payload['elapsed_sec']:.1f} s!", flush=True)


if __name__ == "__main__":
    main()
