#!/usr/bin/env python3
"""
Symmetric 5-Seed Aer Noise Sweep & External Quantinuum TKET (pytket) Pauli-Network Benchmark (v0.3.3).

Part 1 — Symmetric 5-Seed Aer qDRIFT & Qubit-ADAPT-VQE (schema v3.4):
  Completes base seeds (142, 242, 342, 442) for the four remaining stochastic baselines
  (Yu-SA Unr. 9-Class, Yu-SA 5-Class, SA-5Class (L), RSD-5Class Best-5) on 8q OXA-MA+CO2
  and 10q stretched LiH (both Branched and 1D Linear IBM heavy-hex subgraphs), merging
  with existing seed=42 and 5-seed HFCS records so ALL five stochastic methods in Aer are
  100% symmetrically 5-seed evaluated. Recomputes 5-seed vs. 5-seed paired t-tests and
  non-parametric Wilcoxon signed-rank tests under Holm-Bonferroni correction.

Part 2 — External Quantinuum TKET Pauli-Network Compilation (all 7 full 8-16q active spaces):
  Evaluates 13 representative encodings spanning every family (with symmetric 5-base-seed
  averaging for all five stochastic methods) using pytket's PauliSimp (PauliSynthStrat.Sets,
  CXConfigType.Tree) + CliffordSimp(allow_swaps=False) + SynthesiseTket(), routed onto
  IBM's 156-qubit ibm_kingston heavy-hex coupling map across 5 SABRE seeds (42..46).

By default writes to separate ``reproduced_*`` files so committed manuscript JSONs are
never overwritten unless ``--out-aer`` / ``--out-tket`` are explicitly passed.
"""
import argparse
import importlib.util
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
from scipy.stats import t as student_t, wilcoxon
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Operator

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
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
BASE_SEEDS = (42, 142, 242, 342, 442)
TKET_SABRE_SEEDS = (42, 43, 44, 45, 46)

STOCH5_METHODS = [
    "Yu-SA (Unr. 9-Class)",
    "Yu-SA (5-Class)",
    "SA-5Class (L)",
    "RSD-5Class (Best-5)",
    "HFCS (No-S_CNOT)",
    "HFCS (Default)",
]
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
TKET_METHODS = [
    "Jordan-Wigner",
    "JW-Fiedler",
    "Bravyi-Kitaev",
    "JKMN-Sibling",
    "Bonsai-HH (BFS)",
    "HATT (Official)",
    "HATT-Weighted",
    "Yu-SA (Unr. 9-Class)",
    "Yu-SA (5-Class)",
    "SA-5Class (L)",
    "RSD-5Class (Best-5)",
    "HFCS (No-S_CNOT)",
    "HFCS (Span-2 Local)",
    "HFCS (Default)",
]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore
    spec.loader.exec_module(mod)  # type: ignore
    return mod


def _build_mapping(method: str, fham: FermionHamiltonian, base_seed: int, run_v3) -> FermionMapping:
    n = fham.n_qubits
    if method == "Jordan-Wigner":
        return jordan_wigner(n)
    if method == "JW-Fiedler":
        return jw_fiedler(fham)
    if method == "Bravyi-Kitaev":
        return bravyi_kitaev(n)
    if method == "JKMN-Sibling":
        return jkmn_ternary_tree(n, sibling_paired=True)
    if method == "Bonsai-HH (BFS)":
        return run_v3.bonsai_hh_bfs(fham, start_phys=105)
    if method == "HATT (Official)":
        return hatt_official(fham, weighted=False)
    if method == "HATT-Weighted":
        return hatt_official(fham, weighted=True)
    if method == "Yu-SA (Unr. 9-Class)":
        return yu_simulated_annealing(fham, preserve_comp_hf=False, seed=base_seed)
    if method == "Yu-SA (5-Class)":
        return yu_simulated_annealing(fham, preserve_comp_hf=True, seed=base_seed)
    if method == "SA-5Class (L)":
        return yu_simulated_annealing(fham, alpha_avg=0.35, preserve_comp_hf=True, seed=base_seed)
    if method == "RSD-5Class (Best-5)":
        return min(
            [standalone_rsd(fham, alpha_avg=0.35, preserve_comp_hf=True, seed=base_seed + k) for k in range(5)],
            key=lambda m: m.metadata["objective_score"],
        )
    if method == "HFCS (No-S_CNOT)":
        return HFCSMapper(alpha_avg=0.35, preserve_comp_hf=True, allow_s_cnot=False, n_rsd_restarts=5, seed=base_seed).optimize(fham)
    if method == "HFCS (Span-2 Local)":
        return HFCSMapper(alpha_avg=0.35, preserve_comp_hf=True, local_clifford_span=2, n_rsd_restarts=0).optimize(fham)
    if method == "HFCS (Default)":
        return HFCSMapper(alpha_avg=0.35, preserve_comp_hf=True, n_rsd_restarts=5, seed=base_seed).optimize(fham)
    raise ValueError(f"Unknown method: {method}")


def _aer_extra_worker(args):
    sys_key, method, seed, fham, e_casci, br_nodes, lin_nodes = args
    run_v3 = _load_module("run_v3_w", HERE / "run_v3_benchmarks.py")
    aer_mod = _load_module("aer_mod_w", HERE / "run_v3_routed_noise_and_qdrift.py")
    mp_obj = _build_mapping(method, fham, seed, run_v3)
    e_hf = jordan_wigner(fham.n_qubits).hf_energy_analytic(fham)
    assert abs(mp_obj.hf_energy_analytic(fham) - e_hf) < 1e-10
    _, rec = aer_mod._eval_single_method_worker((f"{method}@{seed}", mp_obj, fham, e_casci, br_nodes, lin_nodes))
    return sys_key, method, seed, rec


def _holm(pvals: Dict[Tuple, float]) -> Dict[Tuple, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[Tuple, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * float(p))
        running = max(running, val)
        adj[k] = round(running, 6)
    return adj


def _paired_t_and_wilcoxon(fa: np.ndarray, fb: np.ndarray) -> Tuple[float, float, float, List[float]]:
    diffs = fa - fb
    n = len(diffs)
    md = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(n)
    t_crit = float(student_t.ppf(0.975, df=n - 1))
    ci = [round(md - t_crit * se, 5), round(md + t_crit * se, 5)]
    if se < 1e-15:
        pt = 1.0 if abs(md) < 1e-15 else 0.0
    else:
        pt = float(2.0 * student_t.sf(abs(md / se), df=n - 1))
    if np.allclose(diffs, 0.0):
        pw = 1.0
    else:
        _, pw = wilcoxon(diffs, alternative="two-sided")
        pw = float(pw)
    return md, pt, pw, ci


def _summarize_5seed_aer(seed_recs: Dict[int, Dict]) -> Dict:
    out: Dict = {"seeds": list(BASE_SEEDS), "per_seed": {}}
    for sd in BASE_SEEDS:
        r = seed_recs[sd]
        out["per_seed"][str(sd)] = {
            "w_L1": r["w_L1"],
            "qwc": r["qwc"],
            "qdrift_branched_fid": r["qdrift_branched"]["noisy_state_fidelity_mean"],
            "qdrift_branched_cz": r["qdrift_branched"]["routed_cz_mean"],
            "qdrift_linear_fid": r["qdrift_linear"]["noisy_state_fidelity_mean"],
            "qdrift_linear_cz": r["qdrift_linear"]["routed_cz_mean"],
            "vqe_branched_trex_mHa": r["vqe_branched"]["trex_rich_zne_mHa"],
            "vqe_linear_trex_mHa": r["vqe_linear"]["trex_rich_zne_mHa"],
            "vqe_branched_ro_mHa": r["vqe_branched"]["ro_rich_zne_mHa"],
            "vqe_linear_ro_mHa": r["vqe_linear"]["ro_rich_zne_mHa"],
            "vqe_branched_cz": r["vqe_branched"]["routed_hh_cz"],
            "vqe_linear_cz": r["vqe_linear"]["routed_hh_cz"],
            "vqe_branched_depth": r["vqe_branched"]["routed_hh_depth"],
            "vqe_linear_depth": r["vqe_linear"]["routed_hh_depth"],
            "vqe_hf_cz": r["vqe_branched"]["hf_cz"],
            "qdrift_branched_per_traj": r["qdrift_branched"]["per_trajectory_fidelities"],
            "qdrift_linear_per_traj": r["qdrift_linear"]["per_trajectory_fidelities"],
        }
    for topo in ("qdrift_branched", "qdrift_linear"):
        fids = [seed_recs[sd][topo]["noisy_state_fidelity_mean"] for sd in BASE_SEEDS]
        czs = [seed_recs[sd][topo]["routed_cz_mean"] for sd in BASE_SEEDS]
        avg_traj = np.mean([seed_recs[sd][topo]["per_trajectory_fidelities"] for sd in BASE_SEEDS], axis=0)
        se_t = float(np.std(avg_traj, ddof=1) / math.sqrt(len(avg_traj)))
        ci95_hw = float(student_t.ppf(0.975, df=len(avg_traj) - 1) * se_t)
        out[f"{topo}_fid_mean"] = round(float(np.mean(fids)), 5)
        out[f"{topo}_fid_std"] = round(float(np.std(fids, ddof=1)), 5)
        out[f"{topo}_fid_min"] = round(float(min(fids)), 5)
        out[f"{topo}_fid_max"] = round(float(max(fids)), 5)
        out[f"{topo}_fid_ci95_half"] = round(ci95_hw, 5)
        out[f"{topo}_cz_mean"] = round(float(np.mean(czs)), 1)
        out[f"{topo}_5seed_avg_per_traj"] = [round(float(v), 6) for v in avg_traj]
    for topo in ("vqe_branched", "vqe_linear"):
        tr = [seed_recs[sd][topo]["trex_rich_zne_mHa"] for sd in BASE_SEEDS]
        ro = [seed_recs[sd][topo]["ro_rich_zne_mHa"] for sd in BASE_SEEDS]
        czs = [seed_recs[sd][topo]["routed_hh_cz"] for sd in BASE_SEEDS]
        out[f"{topo}_trex_mean"] = round(float(np.mean(tr)), 3)
        out[f"{topo}_trex_std"] = round(float(np.std(tr, ddof=1)), 3)
        out[f"{topo}_trex_min"] = round(float(min(tr)), 3)
        out[f"{topo}_trex_max"] = round(float(max(tr)), 3)
        out[f"{topo}_ro_mean"] = round(float(np.mean(ro)), 3)
        out[f"{topo}_cz_mean"] = round(float(np.mean(czs)), 1)
    out["qwc_mean"] = round(float(np.mean([seed_recs[sd]["qwc"] for sd in BASE_SEEDS])), 1)
    out["hf_cz_min"] = int(min(seed_recs[sd]["vqe_branched"]["hf_cz"] for sd in BASE_SEEDS))
    out["hf_cz_max"] = int(max(seed_recs[sd]["vqe_branched"]["hf_cz"] for sd in BASE_SEEDS))
    return out


def run_symmetric_5seed_aer(in_aer: Path, out_aer: Path, workers: int) -> None:
    t0 = time.time()
    aer = json.loads(in_aer.read_text())
    run_v3 = _load_module("run_v3_main", HERE / "run_v3_benchmarks.py")
    from pyscf import gto, scf, mp, mcscf

    def build_sys(atoms, basis, ncas, nelecas, name):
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

    fh8, ec8 = build_sys(run_v3.load_oxama_co2_atoms(), "sto-3g", 4, 4, "OXA-MA+CO2_8q")
    fh10, ec10 = build_sys([("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.50))], "6-31g", 5, 4, "LiH_10q")
    sys_info = {
        "OXA_8q": (fh8, ec8, aer["OXA_8q"]["phys_subgraph_branched"], aer["OXA_8q"]["phys_subgraph_linear"]),
        "LiH_10q": (fh10, ec10, aer["LiH_10q"]["phys_subgraph_branched"], aer["LiH_10q"]["phys_subgraph_linear"]),
    }

    extra_methods = ["Yu-SA (Unr. 9-Class)", "Yu-SA (5-Class)", "SA-5Class (L)", "RSD-5Class (Best-5)"]
    tasks = []
    for sk in ("OXA_8q", "LiH_10q"):
        fh, ec, br_n, lin_n = sys_info[sk]
        for m in extra_methods:
            for sd in BASE_SEEDS[1:]:
                tasks.append((sk, m, sd, fh, ec, br_n, lin_n))

    print(f"\n=== PART 1: SYMMETRIC 5-SEED AER SWEEP ({len(tasks)} runs across {workers} workers) ===", flush=True)
    collected: Dict[str, Dict[str, Dict[int, Dict]]] = {sk: {m: {42: aer[sk]["methods"][m]} for m in extra_methods} for sk in ("OXA_8q", "LiH_10q")}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sk, m, sd, rec in pool.map(_aer_extra_worker, tasks):
            collected[sk][m][sd] = rec
            done += 1
            print(
                f"  [{done:2d}/{len(tasks)}] {sk:7s} {m:21s} seed={sd:3d} | "
                f"qD Br={rec['qdrift_branched']['noisy_state_fidelity_mean']:.3f} Lin={rec['qdrift_linear']['noisy_state_fidelity_mean']:.3f} | "
                f"VQE Br={rec['vqe_branched']['trex_rich_zne_mHa']:5.1f} Lin={rec['vqe_linear']['trex_rich_zne_mHa']:5.1f} mHa",
                flush=True,
            )

    # Also build full HFCS spread entry in identical format (using existing hfcs_5seed_aer_spread + seed=42)
    for sk in ("OXA_8q", "LiH_10q"):
        spreads = {}
        for m in extra_methods:
            spreads[m] = _summarize_5seed_aer(collected[sk][m])
        # Build HFCS summary from existing archived per_seed + seed=42 record (preserving identical archived numbers!)
        hsp = aer[sk]["hfcs_5seed_aer_spread"]
        hfcs_entry = {
            "seeds": list(BASE_SEEDS),
            "per_seed": hsp["per_seed"],
        }
        for topo in ("qdrift_branched", "qdrift_linear"):
            avg_t = np.array(hsp[f"{topo}_5seed_avg_per_traj"], dtype=np.float64)
            se_t = float(np.std(avg_t, ddof=1) / math.sqrt(len(avg_t)))
            ci95_hw = float(student_t.ppf(0.975, df=len(avg_t) - 1) * se_t)
            hfcs_entry[f"{topo}_fid_mean"] = hsp[f"{topo}_fid_mean"]
            hfcs_entry[f"{topo}_fid_std"] = hsp[f"{topo}_fid_std"]
            hfcs_entry[f"{topo}_fid_min"] = hsp[f"{topo}_fid_min"]
            hfcs_entry[f"{topo}_fid_max"] = hsp[f"{topo}_fid_max"]
            hfcs_entry[f"{topo}_fid_ci95_half"] = round(ci95_hw, 5)
            hfcs_entry[f"{topo}_cz_mean"] = hsp[f"{topo}_cz_mean"]
            hfcs_entry[f"{topo}_5seed_avg_per_traj"] = hsp[f"{topo}_5seed_avg_per_traj"]
        for topo_v, key_v in (("vqe_branched", "vqe_branched_trex_mHa"), ("vqe_linear", "vqe_linear_trex_mHa")):
            vals = [hsp["per_seed"][str(sd)][key_v] for sd in BASE_SEEDS]
            hfcs_entry[f"{topo_v}_trex_mean"] = round(float(np.mean(vals)), 3)
            hfcs_entry[f"{topo_v}_trex_std"] = round(float(np.std(vals, ddof=1)), 3)
            hfcs_entry[f"{topo_v}_trex_min"] = round(float(min(vals)), 3)
            hfcs_entry[f"{topo_v}_trex_max"] = round(float(max(vals)), 3)
        spreads["HFCS (Default)"] = hfcs_entry
        aer[sk]["stochastic_5seed_aer_spreads"] = spreads

    # Symmetric 5-seed vs 5-seed Holm-Bonferroni (both paired t-test AND Wilcoxon!)
    all_competitors = [m for m in aer["OXA_8q"]["methods"].keys() if m != "HFCS (Default)"]
    p_t_all, p_w_all, p_t_nonL, p_w_nonL, deltas = {}, {}, {}, {}, {}
    for sk in ("OXA_8q", "LiH_10q"):
        for topo in ("qdrift_branched", "qdrift_linear"):
            fa = np.array(aer[sk]["stochastic_5seed_aer_spreads"]["HFCS (Default)"][f"{topo}_5seed_avg_per_traj"])
            for c in all_competitors:
                if c in aer[sk]["stochastic_5seed_aer_spreads"]:
                    fb = np.array(aer[sk]["stochastic_5seed_aer_spreads"][c][f"{topo}_5seed_avg_per_traj"])
                else:
                    fb = np.array(aer[sk]["methods"][c][topo]["per_trajectory_fidelities"])
                md, pt, pw, ci = _paired_t_and_wilcoxon(fa, fb)
                k = (sk, topo, c)
                deltas[k] = (md, ci)
                p_t_all[k] = pt
                p_w_all[k] = pw
                if c in NON_L_BASELINES:
                    p_t_nonL[k] = pt
                    p_w_nonL[k] = pw

    adj_t_44 = _holm(p_t_all)
    adj_w_44 = _holm(p_w_all)
    adj_t_32 = _holm(p_t_nonL)
    adj_w_32 = _holm(p_w_nonL)

    def _pack_summary(adj44, adj32, raw_all):
        sig44 = sum(1 for k, p in adj44.items() if p < 0.05 and deltas[k][0] > 0)
        sig44_nonL = sum(1 for k, p in adj44.items() if k[2] in NON_L_BASELINES and p < 0.05 and deltas[k][0] > 0)
        sig32 = sum(1 for k, p in adj32.items() if p < 0.05 and deltas[k][0] > 0)
        return {
            "n_all_comparisons": len(adj44),
            "all_holm_sig_pos": sig44,
            "all_nonL_holm_sig_pos": sig44_nonL,
            "n_nonL_comparisons": len(adj32),
            "nonL_subset_holm_sig_pos": sig32,
            "nonL_subset_max_p_holm": round(max(adj32.values()), 6),
            "all_non_sig": sorted([list(k) + [round(deltas[k][0], 5), round(raw_all[k], 5), p] for k, p in adj44.items() if p >= 0.05], key=lambda r: r[-1]),
            "nonL_subset_non_sig": sorted([list(k) + [round(deltas[k][0], 5), round(raw_all[k], 5), p] for k, p in adj32.items() if p >= 0.05], key=lambda r: r[-1]),
            "L_weighted_p_holm_44": {f"{k[0]}|{k[1]}|{k[2]}": p for k, p in adj44.items() if k[2] not in NON_L_BASELINES},
        }

    aer["schema_version"] = "3.4"
    aer["symmetric_5seed_aer_elapsed_sec"] = round(time.time() - t0, 1)
    aer["symmetric_5seed_holm_summary"] = {
        "paired_t_test": _pack_summary(adj_t_44, adj_t_32, p_t_all),
        "wilcoxon_signed_rank": _pack_summary(adj_w_44, adj_w_32, p_w_all),
    }
    out_aer.parent.mkdir(parents=True, exist_ok=True)
    out_aer.write_text(json.dumps(aer, indent=2))
    print(f"\nSAVED symmetric 5-seed Aer JSON -> {out_aer} in {aer['symmetric_5seed_aer_elapsed_sec']:.1f} s!", flush=True)
    print("Symmetric 5-seed Holm summary:", json.dumps(aer["symmetric_5seed_holm_summary"], indent=2), flush=True)


def _tket_compile_single_worker(args):
    sys_name, method, seed, fham = args
    from pytket.circuit import Circuit, PauliExpBox, Pauli
    from pytket.passes import PauliSimp, SynthesiseTket, CliffordSimp
    from pytket.transform import PauliSynthStrat, CXConfigType
    from pytket.qasm import circuit_to_qasm_str

    run_v3 = _load_module("run_v3_tk", HERE / "run_v3_benchmarks.py")
    mp = _build_mapping(method, fham, seed, run_v3)
    qham = mp.map_hamiltonian(fham)
    n = fham.n_qubits
    pmap = {(0, 0): Pauli.I, (1, 0): Pauli.X, (0, 1): Pauli.Z, (1, 1): Pauli.Y}

    t0 = time.time()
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
            c.add_pauliexpbox(PauliExpBox(ps, float(2.0 * 0.1 * coeff / math.pi)), active)

    PauliSimp(strat=PauliSynthStrat.Sets, cx_config=CXConfigType.Tree).apply(c)
    CliffordSimp(allow_swaps=False).apply(c)
    SynthesiseTket().apply(c)
    log_2q = int(c.n_2qb_gates())
    qc_tk = QuantumCircuit.from_qasm_str(circuit_to_qasm_str(c))

    deps, czs = [], []
    for ts in TKET_SABRE_SEEDS:
        tqc = transpile(
            qc_tk,
            coupling_map=run_v3.KINGSTON_CM,
            basis_gates=["cz", "rz", "sx", "x"],
            optimization_level=3,
            seed_transpiler=ts,
        )
        deps.append(int(tqc.depth()))
        czs.append(int(tqc.count_ops().get("cz", 0)))

    return sys_name, method, seed, {
        "logical_2q": log_2q,
        "dep_med": float(np.median(deps)),
        "cz_med": float(np.median(czs)),
        "dep_seeds": deps,
        "cz_seeds": czs,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def run_tket_external_compiler(out_tket: Path, workers: int) -> None:
    import pytket
    from pytket.circuit import Circuit, PauliExpBox, Pauli
    from pytket.passes import PauliSimp, SynthesiseTket, CliffordSimp
    from pytket.transform import PauliSynthStrat, CXConfigType
    from pytket.qasm import circuit_to_qasm_str

    t0 = time.time()
    # Unitary fidelity verification on 4q commuting Hamiltonian
    h1 = np.array([[-1.25, 0.15], [0.15, -0.47]])
    h2 = np.zeros((2, 2, 2, 2))
    h2[0, 0, 0, 0], h2[1, 1, 1, 1] = 0.67, 0.70
    h2[0, 0, 1, 1] = h2[1, 1, 0, 0] = 0.66
    h2[0, 1, 0, 1] = h2[0, 1, 1, 0] = h2[1, 0, 0, 1] = h2[1, 0, 1, 0] = 0.18
    fh4 = FermionHamiltonian.from_spatial_integrals(h1, h2, 0.71, 2)
    qham4 = {k: v for k, v in HFCSMapper().optimize(fh4).map_hamiltonian(fh4).items() if k[0] == 0}
    c4 = Circuit(4)
    for (x, z), coeff in qham4.items():
        if z == 0:
            continue
        act = [q for q in range(4) if (z >> q) & 1]
        c4.add_pauliexpbox(PauliExpBox([Pauli.Z] * len(act), float(2.0 * 0.2 * coeff / math.pi)), act)
    PauliSimp(strat=PauliSynthStrat.Sets, cx_config=CXConfigType.Tree).apply(c4)
    CliffordSimp(allow_swaps=False).apply(c4)
    SynthesiseTket().apply(c4)
    U_tk = Operator(QuantumCircuit.from_qasm_str(circuit_to_qasm_str(c4))).data
    diag = np.zeros(16)
    for (_, z), coeff in qham4.items():
        if z == 0:
            continue
        for s in range(16):
            diag[s] += coeff * (-1.0 if (bin(s & z).count("1") & 1) else 1.0)
    U_ex = np.diag(np.exp(-1j * 0.2 * diag))
    unitary_fid = float(abs(np.trace(U_tk.conj().T @ U_ex)) / 16.0)
    assert unitary_fid > 1.0 - 1e-11, f"TKET unitary check failed: {unitary_fid}"

    run_v3 = _load_module("run_v3_tk_main", HERE / "run_v3_benchmarks.py")
    oxa_atoms = run_v3.load_oxama_co2_atoms()
    full_specs = [
        ("OXA-MA+CO2_8q", oxa_atoms, "sto-3g", 4, 4, 1e-6),
        ("LiH_10q", [("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, 2.50))], "6-31g", 5, 4, 1e-6),
        ("H2O_12q", [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 1.4256, 1.0977)), ("H", (0.0, -1.4256, 1.0977))], "6-31g", 6, 6, 1e-6),
        ("N2_12q", [("N", (0.0, 0.0, 0.0)), ("N", (0.0, 0.0, 2.00))], "sto-3g", 6, 6, 1e-6),
        ("CO2_12q", [("C", (0.0, 0.0, 0.0)), ("O", (0.0, 1.1826, 0.4898)), ("O", (0.0, -1.1826, 0.4898))], "6-31g", 6, 6, 1e-6),
        ("OXA-MA+CO2_12q", oxa_atoms, "sto-3g", 6, 6, 1e-6),
        ("H2O_16q", [("O", (0.0, 0.0, 0.0)), ("H", (0.0, 1.4256, 1.0977)), ("H", (0.0, -1.4256, 1.0977))], "6-31g*", 8, 8, 1e-6),
    ]

    fhams = {nm: run_v3.build_cas_fham(at, bs, nc, ne, nm, tol=tl) for nm, at, bs, nc, ne, tl in full_specs}
    tasks = []
    for nm, *_ in full_specs:
        fh = fhams[nm]
        for m in TKET_METHODS:
            seeds = BASE_SEEDS if m in STOCH5_METHODS else (42,)
            for sd in seeds:
                tasks.append((nm, m, sd, fh))

    print(f"\n=== PART 2: EXTERNAL TKET v{pytket.__version__} PAULI-NETWORK BENCHMARK ({len(tasks)} runs, {workers} workers) ===", flush=True)
    raw: Dict[str, Dict[str, Dict[int, Dict]]] = {nm: {m: {} for m in TKET_METHODS} for nm, *_ in full_specs}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for nm, m, sd, rec in pool.map(_tket_compile_single_worker, tasks):
            raw[nm][m][sd] = rec
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"  [{done:3d}/{len(tasks)}] {nm:15s} {m:20s} seed={sd:3d} log2q={rec['logical_2q']:5d} dep={rec['dep_med']:7.0f} cz={rec['cz_med']:6.0f}", flush=True)

    systems_out = []
    for nm, *_ in full_specs:
        m_out = {}
        for m in TKET_METHODS:
            sdict = raw[nm][m]
            log_vals = [sdict[s]["logical_2q"] for s in sorted(sdict)]
            dep_vals = [sdict[s]["dep_med"] for s in sorted(sdict)]
            cz_vals = [sdict[s]["cz_med"] for s in sorted(sdict)]
            m_out[m] = {
                "n_base_seeds": len(sdict),
                "logical_2q_mean": round(float(np.mean(log_vals)), 1),
                "dep_med_mean": round(float(np.mean(dep_vals)), 1),
                "cz_med_mean": round(float(np.mean(cz_vals)), 1),
                "per_seed": {str(s): sdict[s] for s in sorted(sdict)},
            }
        systems_out.append({"molecule": nm, "n_qubits": fhams[nm].n_qubits, "methods": m_out})

    # Compute geometric-mean ratios relative to Bravyi-Kitaev across all 7 full systems
    def gmean(vals):
        return float(np.exp(np.mean(np.log(np.array(vals, dtype=float)))))

    gm_vs_bk = {}
    for m in TKET_METHODS:
        gm_vs_bk[m] = {
            "logical_2q_ratio": round(gmean([s["methods"][m]["logical_2q_mean"] / s["methods"]["Bravyi-Kitaev"]["logical_2q_mean"] for s in systems_out]), 4),
            "dep_ratio": round(gmean([s["methods"][m]["dep_med_mean"] / s["methods"]["Bravyi-Kitaev"]["dep_med_mean"] for s in systems_out]), 4),
            "cz_ratio": round(gmean([s["methods"][m]["cz_med_mean"] / s["methods"]["Bravyi-Kitaev"]["cz_med_mean"] for s in systems_out]), 4),
        }

    payload = {
        "schema_version": "3.4",
        "pytket_version": pytket.__version__,
        "tket_pipeline": "PauliSimp(Sets, Tree) -> CliffordSimp(allow_swaps=False) -> SynthesiseTket -> Qiskit opt_level=3 ibm_kingston SABRE (5 seeds: 42..46)",
        "unitary_check_4q_fidelity": round(unitary_fid, 12),
        "elapsed_sec": round(time.time() - t0, 1),
        "stochastic_5seed_methods": STOCH5_METHODS,
        "geom_mean_vs_bk": gm_vs_bk,
        "systems": systems_out,
    }
    out_tket.parent.mkdir(parents=True, exist_ok=True)
    out_tket.write_text(json.dumps(payload, indent=2))
    print(f"\nSAVED external TKET JSON -> {out_tket} in {payload['elapsed_sec']:.1f} s!", flush=True)
    print("\n=== TKET GEOMETRIC MEAN RATIOS VS BK (7 FULL 8-16q ACTIVE SPACES) ===")
    for m, r in gm_vs_bk.items():
        tag = "*" if m in STOCH5_METHODS else " "
        print(f"  {m:22s}{tag} | log2q={r['logical_2q_ratio']:.3f} | dep={r['dep_ratio']:.2f} | cz={r['cz_ratio']:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run symmetric 5-seed Aer sweep and external TKET Pauli-network benchmark.")
    parser.add_argument("--in-aer", type=Path, default=DATA / "v3_routed_noise_and_qdrift.json")
    parser.add_argument("--out-aer", type=Path, default=DATA / "reproduced_v3_routed_noise_and_qdrift.json")
    parser.add_argument("--out-tket", type=Path, default=DATA / "reproduced_v3_tket_pauli_network.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--skip-aer", action="store_true")
    parser.add_argument("--skip-tket", action="store_true")
    args = parser.parse_args()

    if not args.skip_tket:
        run_tket_external_compiler(args.out_tket, workers=args.workers)
    if not args.skip_aer:
        run_symmetric_5seed_aer(args.in_aer, args.out_aer, workers=args.workers)


if __name__ == "__main__":
    main()
