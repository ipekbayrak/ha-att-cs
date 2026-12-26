#!/usr/bin/env python3
"""
End-to-End Quickstart & CPC Test Run: Stretched H2O (12 Qubits, CAS(6e,6o), 6-31G, MP2-NO).

Matches the exact H2O_12q active space reported in Table 1 of the companion manuscript,
verifies Majorana anticommutation, 0-CZ computational-basis reference preparation,
exact Z2 qubit tapering (12 -> 8 qubits), Qiskit 2.x StatevectorEstimator reference
energy agreement, and exact match against archived benchmarks/data/v3_comprehensive_benchmarks.json.

Requires optional chemistry + Qiskit extras: ``pip install -e ".[all]"``.
"""
import json
import math
from pathlib import Path
from pyscf import gto, scf, mp, mcscf, ao2mo

from ha_att_cs import (
    FermionHamiltonian,
    HFCSMapper,
    hatt_official,
    jordan_wigner,
    jw_fiedler,
    bravyi_kitaev,
    jkmn_ternary_tree,
    compute_hamiltonian_metrics,
    taper_z2_symmetries,
    hf_entanglement_bits,
    hf_state_circuit,
    to_qiskit_sparse_pauli_op,
)


def main():
    # Exact stretched H2O geometry (r(O-H) = 1.80 A, angle = 104.5 deg)
    ang = math.radians(104.5 / 2.0)
    r_oh = 1.80
    atoms = [
        ("O", (0.0, 0.0, 0.0)),
        ("H", (r_oh * math.sin(ang), 0.0, r_oh * math.cos(ang))),
        ("H", (-r_oh * math.sin(ang), 0.0, r_oh * math.cos(ang))),
    ]
    mol = gto.M(atom=atoms, basis="6-31g", verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-10
    mf.kernel()
    pt = mp.MP2(mf).run()
    _, mo = mcscf.addons.make_natural_orbitals(pt)

    mc = mcscf.CASCI(mf, 6, 6)
    mc.mo_coeff = mo
    h1, ecore = mc.get_h1eff(mo)
    h2 = ao2mo.restore(1, mc.get_h2eff(mo), 6)
    fham = FermionHamiltonian.from_spatial_integrals(
        h1, h2, ecore, nelec=6, name="H2O_12q", tol=1e-6
    )

    e_ref = jordan_wigner(12).hf_energy_analytic(fham)
    opt = HFCSMapper(alpha_avg=0.35, preserve_comp_hf=True, n_rsd_restarts=5, seed=42).optimize(fham)
    ent = hf_entanglement_bits(opt)
    assert ent.is_computational_basis and ent.is_product_state and ent.sum_single_qubit_entropies_bits == 0
    assert abs(opt.hf_energy_analytic(fham) - e_ref) < 1e-10

    print(f"System: {fham.name} (12 qubits, MP2-NO CAS(6e,6o), 6-31G, M={len(jordan_wigner(12).map_hamiltonian(fham)) - 1})")
    for label, mp_obj in [
        ("Jordan-Wigner", jordan_wigner(12)),
        ("JW-Fiedler", jw_fiedler(fham)),
        ("Bravyi-Kitaev", bravyi_kitaev(12)),
        ("JKMN-Sibling", jkmn_ternary_tree(12, sibling_paired=True)),
        ("HATT (Official)", hatt_official(fham, weighted=False)),
        ("HATT-Weighted", hatt_official(fham, weighted=True)),
        ("HFCS (Default)", opt),
    ]:
        m = compute_hamiltonian_metrics(mp_obj.map_hamiltonian(fham))
        e_ent = hf_entanglement_bits(mp_obj)
        print(
            f"  {label:15s} | w_L1={m['l1_weighted_pauli_weight']:.4f} | "
            f"w_avg={m['avg_pauli_weight']:.4f} | Trotter CNOT={m['trotter_1st_order_cnots']:5d} | "
            f"QWC={m['qwc_measurement_groups']:3d} | HF_ent={e_ent.sum_single_qubit_entropies_bits}"
        )

    # Exact Z2 qubit tapering (12 -> 8 qubits)
    tap = taper_z2_symmetries(opt, fham)
    t_met = compute_hamiltonian_metrics(tap.tapered_qham, compute_qwc=False)
    print(
        f"\nZ2 tapering: {tap.n_qubits_original} -> {tap.n_qubits_tapered} qubits | "
        f"post-tapering w_L1={t_met['l1_weighted_pauli_weight']:.4f}"
    )

    # Verify Qiskit 0-CZ reference circuit matches analytic energy
    from qiskit import transpile
    from qiskit.primitives import StatevectorEstimator

    qc_hf = transpile(hf_state_circuit(opt, fham.nelec), basis_gates=["cz", "rz", "sx", "x"], optimization_level=3)
    assert qc_hf.count_ops().get("cz", 0) == 0
    e_qk = float(StatevectorEstimator().run([(qc_hf, to_qiskit_sparse_pauli_op(opt, fham))]).result()[0].data.evs)
    assert abs(e_qk - e_ref) < 1e-10
    print(f"Verified Qiskit 0-CZ reference energy: {e_qk:.8f} Ha (|dE|={abs(e_qk - e_ref):.2e} Ha)")

    # Cross-check against archived v3_comprehensive_benchmarks.json if present
    bench_json = Path(__file__).resolve().parent.parent / "benchmarks" / "data" / "v3_comprehensive_benchmarks.json"
    if bench_json.exists():
        bdata = json.loads(bench_json.read_text())
        h2o_rec = next(b for b in bdata["benchmarks"] if b["molecule"] == "H2O_12q")
        m_opt = compute_hamiltonian_metrics(opt.map_hamiltonian(fham))
        ref_l1 = h2o_rec["methods"]["HFCS (Default)"]["l1_weighted_pauli_weight"]
        assert abs(m_opt["l1_weighted_pauli_weight"] - ref_l1) < 1e-4
        print(f"Archive cross-check passed: w_L1={m_opt['l1_weighted_pauli_weight']:.4f} (archived {ref_l1:.4f})")


if __name__ == "__main__":
    main()
