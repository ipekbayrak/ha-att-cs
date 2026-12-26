"""Comprehensive cross-platform verification suite for ``ha_att_cs``.

Core tests require ONLY ``numpy`` (running cleanly on Linux, macOS, and Windows).
Optional adapter and chemistry tests gracefully skip via ``pytest.importorskip``.
"""
import numpy as np
import pytest

from ha_att_cs import (
    FermionHamiltonian,
    FermionMapping,
    HAATTCSMapper,
    HFEntanglementResult,
    asymmetric_ternary_tree,
    jordan_wigner,
    jw_fiedler,
    parity_mapping,
    bravyi_kitaev,
    jkmn_ternary_tree,
    compute_hamiltonian_metrics,
    hf_entanglement_bits,
    hf_state_circuit,
    to_qiskit_sparse_pauli_op,
    trotter_circuit,
    to_pennylane_hamiltonian,
    verify_majorana_algebra,
)
from ha_att_cs.symplectic import (
    apply_cnot,
    apply_cz,
    apply_hadamard,
    apply_s_gate,
    hermitian_phase,
    pauli_anticommutes,
    pauli_mul,
    pauli_to_str,
    pauli_weight,
)


# ---------------------------------------------------------------------------
# Pure-NumPy Molecular Integral Fixtures (zero external dependencies)
# ---------------------------------------------------------------------------
def _make_h2_sto3g_4q() -> FermionHamiltonian:
    """8-digit H2 / STO-3G spatial MO integral fixture (4 qubits, 2 electrons).

    Exact energies for this fixture:
      E_HF  = 2*h1[0,0] + h2[0,0,0,0] + ecore = -1.11668562 Ha
      E_FCI = -1.13727017 Ha
    """
    h1 = np.array([[-1.25247749, 0.0], [0.0, -0.47593427]], dtype=np.float64)
    h2 = np.zeros((2, 2, 2, 2), dtype=np.float64)
    h2[0, 0, 0, 0] = 0.67449317
    h2[1, 1, 1, 1] = 0.69739706
    h2[0, 0, 1, 1] = h2[1, 1, 0, 0] = 0.66347210
    h2[0, 1, 0, 1] = h2[0, 1, 1, 0] = h2[1, 0, 0, 1] = h2[1, 0, 1, 0] = 0.18128752
    return FermionHamiltonian.from_spatial_integrals(h1, h2, ecore=0.71377619, nelec=2, name="H2_4q")


def _make_synthetic_8q(seed: int = 7) -> FermionHamiltonian:
    """Deterministic Hermitian 8-qubit molecular-like spatial integral fixture."""
    rng = np.random.default_rng(seed)
    ncas = 4
    A = rng.normal(0.0, 0.18, size=(ncas, ncas))
    h1 = 0.5 * (A + A.T) + np.diag([-1.8, -1.1, -0.35, 0.25])
    B = rng.normal(0.0, 0.12, size=(ncas, ncas, 3))
    B = 0.5 * (B + np.swapaxes(B, 0, 1))
    h2 = np.einsum("pqa,rsa->pqrs", B, B)
    for p in range(ncas):
        h2[p, p, p, p] += 0.55
        for q in range(ncas):
            if p != q:
                h2[p, p, q, q] += 0.35
    return FermionHamiltonian.from_spatial_integrals(h1, h2, ecore=1.25, nelec=4, name="synth_8q")


def _pauli_matrix(x: int, z: int, p: int, n: int) -> np.ndarray:
    """Exact 2^n x 2^n matrix of (i**p) * prod_q X_q^{x_q} Z_q^{z_q} (qubit 0 = LSB)."""
    I2 = np.eye(2, dtype=np.complex128)
    X2 = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    Z2 = np.array([[1, 0], [0, -1]], dtype=np.complex128)
    mat = np.array([[1.0]], dtype=np.complex128)
    for q in range(n - 1, -1, -1):
        op = I2
        if (x >> q) & 1:
            op = op @ X2
        if (z >> q) & 1:
            op = op @ Z2
        mat = np.kron(mat, op)
    return (1j ** (p & 3)) * mat


def _full_matrix(mp: FermionMapping, fham: FermionHamiltonian) -> np.ndarray:
    n = fham.n_qubits
    qham = mp.map_hamiltonian(fham)
    M = np.zeros((1 << n, 1 << n), dtype=np.complex128)
    for (x, z), c in qham.items():
        M += c * _pauli_matrix(x, z, hermitian_phase(x, z), n)
    return M


# ---------------------------------------------------------------------------
# 1. Exact Symplectic Algebra & Matrix-Verified Conjugation Signs
# ---------------------------------------------------------------------------
def test_symplectic_basic_helpers():
    assert pauli_weight(0b101, 0b011) == 3
    assert pauli_to_str(0b11, 0b10, 3, reverse=False) == "XYI"
    assert pauli_to_str(0b11, 0b10, 3, reverse=True) == "IYX"
    assert pauli_anticommutes(0b01, 0b00, 0b00, 0b01) is True
    assert pauli_anticommutes(0b11, 0b00, 0b00, 0b11) is False
    assert pauli_mul(1, 0, 0, 0, 1, 0) == (1, 1, 0)
    assert pauli_mul(0, 1, 0, 1, 0, 0) == (1, 1, 2)


def test_exact_unitary_clifford_conjugation_all_16_two_qubit_paulis():
    """Verify apply_cnot, apply_cz, apply_s_gate, apply_hadamard match exact U P U^dagger matrices."""
    paulis = [(x, z, hermitian_phase(x, z)) for x in range(4) for z in range(4)]

    CNOT_01 = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=np.complex128)
    CNOT_10 = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=np.complex128)
    CZ_01 = np.diag([1, 1, 1, -1]).astype(np.complex128)
    S_0 = np.kron(np.eye(2), np.diag([1, 1j]))
    H_1 = np.kron(np.array([[1, 1], [1, -1]]) / np.sqrt(2), np.eye(2))

    checks = [
        (apply_cnot(paulis, 0, 1), CNOT_01),
        (apply_cnot(paulis, 1, 0), CNOT_10),
        (apply_cz(paulis, 0, 1), CZ_01),
        (apply_s_gate(paulis, 0), S_0),
        (apply_hadamard(paulis, 1), H_1),
    ]
    for conj_list, U in checks:
        for (x0, z0, p0), (x1, z1, p1) in zip(paulis, conj_list):
            M_expected = U @ _pauli_matrix(x0, z0, p0, 2) @ U.conj().T
            M_actual = _pauli_matrix(x1, z1, p1, 2)
            assert np.allclose(M_actual, M_expected, atol=1e-12)


def test_symplectic_error_handling():
    jw = jordan_wigner(2).gammas
    with pytest.raises(ValueError):
        apply_cnot(jw, 0, 0)
    with pytest.raises(ValueError):
        apply_cz(jw, 1, 1)
    with pytest.raises(ValueError):
        verify_majorana_algebra(jw[:-1], 2)


# ---------------------------------------------------------------------------
# 2. Core Mappings, Absolute Energy Anchor, Complete 5/9-Class Move Proofs
# ---------------------------------------------------------------------------
def test_h2_sto3g_absolute_hf_and_fci_energy_anchor_pure_numpy():
    """Anchor integral conventions to absolute H2/STO-3G literature energies (zero external deps)."""
    fham = _make_h2_sto3g_4q()
    jw = jordan_wigner(4)
    e_hf = jw.hf_energy_analytic(fham)
    evals_ref = np.linalg.eigvalsh(_full_matrix(jw, fham))

    # Absolute reference values for H2/STO-3G at R=0.7414 A (exact from 8-digit integral fixture)
    assert abs(e_hf - (-1.11668562)) < 1e-6
    assert abs(evals_ref[0] - (-1.13727017)) < 2e-5

    for mp in [
        jw_fiedler(fham),
        parity_mapping(4),
        bravyi_kitaev(4),
        jkmn_ternary_tree(4),
        jkmn_ternary_tree(4, sibling_paired=True),
        asymmetric_ternary_tree(fham),
        HAATTCSMapper(preserve_comp_hf=True).optimize(fham),
        HAATTCSMapper(preserve_comp_hf=False).optimize(fham),
    ]:
        assert abs(mp.hf_energy_analytic(fham) - e_hf) < 1e-11
        assert np.allclose(np.linalg.eigvalsh(_full_matrix(mp, fham)), evals_ref, atol=1e-10)


def test_all_9_two_qubit_clifford_weight_classes_and_5_hadamard_free_completeness():
    """Verify mathematically that our 5 Hadamard-free and 9 total moves hit all 5 and 9 weight classes."""
    all_16 = [(x, z, hermitian_phase(x, z)) for x in range(4) for z in range(4)]

    def weight_profile(conj_list):
        return tuple(pauli_weight(x, z) for x, z, _ in conj_list)

    # 5 Hadamard-free classes on qubit pair (0, 1):
    hf_free_profiles = {
        "CZ(0,1)": weight_profile(apply_cz(all_16, 0, 1)),
        "CNOT(0,1)": weight_profile(apply_cnot(all_16, 0, 1)),
        "CNOT(1,0)": weight_profile(apply_cnot(all_16, 1, 0)),
        "S_CNOT(0,1)": weight_profile(apply_cnot(apply_s_gate(all_16, 1), 0, 1)),
        "S_CNOT(1,0)": weight_profile(apply_cnot(apply_s_gate(all_16, 0), 1, 0)),
    }
    assert len(set(hf_free_profiles.values())) == 5

    # 4 remaining unrestricted classes on qubit pair (0, 1):
    unr_extra_profiles = {
        "H_CNOT(0,1)": weight_profile(apply_cnot(apply_hadamard(all_16, 0), 0, 1)),
        "HS_CNOT(0,1)": weight_profile(apply_cnot(apply_s_gate(apply_hadamard(all_16, 0), 1), 0, 1)),
        "HS_CNOT(1,0)": weight_profile(apply_cnot(apply_s_gate(apply_hadamard(all_16, 1), 0), 1, 0)),
        "SHS_CNOT(0,1)": weight_profile(
            apply_cnot(apply_s_gate(apply_hadamard(apply_s_gate(all_16, 0), 0), 1), 0, 1)
        ),
    }
    all_9 = {**hf_free_profiles, **unr_extra_profiles}
    assert len(set(all_9.values())) == 9


def test_clifford_descent_selects_s_cnot_and_unrestricted_moves_and_matches_exact_score():
    """Verify _clifford_steepest_descent actively selects S_CNOT, H_CNOT, HS_CNOT, and SHS_CNOT."""
    # Start from CNOT(0,1) applied to JW(3) (strictly inside G_comp):
    #   (0,2) -> Y_0 (wt 1), (0,3) -> X_0 Z_1 (wt 2), (2,3) -> Z_0 Z_1 (wt 2).
    # Conjugating start_g by local Cliffords rotates the unique optimal weight class across
    # (Y, Z) -> S_CNOT, (X, X) -> H_CNOT, (X, Y) -> HS_CNOT, and (Y, Y) -> SHS_CNOT.
    start_g = apply_cnot(jordan_wigner(3).gammas, 0, 1)
    fham = FermionHamiltonian(
        n_qubits=3, nelec=1, ecore=0.0,
        majorana_terms={(0, 2): 10.0j, (0, 3): 10.0j, (2, 3): 10.0j, (4, 5): 0.1j},
        name="class_witness",
    )

    opt_hf = HAATTCSMapper(preserve_comp_hf=True, alpha_avg=0.35)
    g_sc, sc_sc, moves_sc, conv_sc, evals_sc = opt_hf._clifford_steepest_descent(fham, start_g)
    assert moves_sc == [("S_CNOT", 1, 0)]
    assert conv_sc is True and evals_sc > 0
    _, _, W_sc, C_sc = opt_hf._to_arrays(fham, g_sc)
    assert abs(sc_sc - opt_hf._score_arrays(W_sc, C_sc)) < 1e-10

    opt_unr = HAATTCSMapper(preserve_comp_hf=False, alpha_avg=0.35)
    witness_cases = [
        ("H_CNOT", apply_hadamard(apply_s_gate(start_g, 0), 1)),
        ("HS_CNOT", apply_s_gate(apply_hadamard(apply_s_gate(start_g, 0), 1), 1)),
        ("SHS_CNOT", apply_s_gate(apply_hadamard(start_g, 1), 1)),
    ]
    for expected_kind, g_init in witness_cases:
        g_out, sc_out, mvs, conv, _ = opt_unr._clifford_steepest_descent(fham, g_init)
        assert len(mvs) >= 1 and mvs[0][0] == expected_kind
        assert conv is True
        _, _, W_out, C_out = opt_unr._to_arrays(fham, g_out)
        assert abs(sc_out - opt_unr._score_arrays(W_out, C_out)) < 1e-10


def test_majorana_algebra_all_encodings_pure_numpy():
    fham = _make_synthetic_8q()
    n = fham.n_qubits
    for mp in [
        jordan_wigner(n),
        jw_fiedler(fham),
        parity_mapping(n),
        bravyi_kitaev(n),
        jkmn_ternary_tree(n, sibling_paired=False),
        jkmn_ternary_tree(n, sibling_paired=True),
        asymmetric_ternary_tree(fham),
        HAATTCSMapper(use_clifford=True, preserve_comp_hf=True).optimize(fham),
        HAATTCSMapper(use_clifford=True, preserve_comp_hf=False).optimize(fham),
        HAATTCSMapper(use_clifford=True, local_clifford_span=2).optimize(fham),
    ]:
        assert verify_majorana_algebra(mp.gammas, n)


def test_preserve_comp_hf_conflict_raises_value_error():
    """Regression test (B4): use_clifford=False with preserve_comp_hf=True must raise ValueError."""
    fham = _make_h2_sto3g_4q()
    with pytest.raises(ValueError, match="preserve_comp_hf=True"):
        HAATTCSMapper(use_clifford=False, preserve_comp_hf=True).optimize(fham)


def test_odd_qubit_spinless_chain_jw_fiedler_and_optimizer():
    """Regression test: odd spin-orbital counts (>= 5) must work without IndexError."""
    n = 5
    h1 = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        h1[i, i + 1] = h1[i + 1, i] = -1.0
    h2 = np.zeros((n, n, n, n), dtype=np.float64)
    fham5 = FermionHamiltonian.from_spin_orbital_integrals(h1, h2, ecore=0.0, nelec=2, name="chain_5q")
    mp_f = jw_fiedler(fham5)
    mp_opt = HAATTCSMapper(preserve_comp_hf=True).optimize(fham5)
    assert verify_majorana_algebra(mp_f.gammas, n)
    assert verify_majorana_algebra(mp_opt.gammas, n)
    e_jw = jordan_wigner(n).hf_energy_analytic(fham5)
    assert abs(mp_f.hf_energy_analytic(fham5) - e_jw) < 1e-11
    assert abs(mp_opt.hf_energy_analytic(fham5) - e_jw) < 1e-11


def test_remark1_defaults_and_structured_hf_entanglement_result():
    fham = _make_synthetic_8q()
    mapper = HAATTCSMapper()
    assert mapper.preserve_comp_hf is True
    assert mapper.max_clifford_moves == 64
    opt = mapper.optimize(fham)
    res = hf_entanglement_bits(opt)
    assert isinstance(res, HFEntanglementResult)
    assert res.is_computational_basis and res.is_product_state and res.sum_single_qubit_entropies_bits == 0
    is_comp, is_prod, ent_bits = res  # backward-compatible tuple unpacking
    assert is_comp and is_prod and ent_bits == 0
    with pytest.warns(DeprecationWarning):
        m_dep = HAATTCSMapper(max_clifford_passes=4)
        assert m_dep.max_clifford_moves == 4


def test_randomized_all_6_move_deltas_match_exact_weight_recomputation():
    """Property test: verify bitwise delta formulas match exact recomputation across all 6 move types."""
    rng = np.random.default_rng(123)
    fham = _make_synthetic_8q(seed=19)
    n = fham.n_qubits
    mapper = HAATTCSMapper(alpha_avg=0.35, preserve_comp_hf=False)
    gammas = list(jw_fiedler(fham).gammas)
    # Apply 6 random Cliffords to scramble starting mapping into a general stabilizer frame
    for _ in range(6):
        a, b = rng.choice(n, size=2, replace=False)
        gammas = apply_cnot(apply_s_gate(apply_hadamard(gammas, int(a)), int(b)), int(a), int(b))

    X, Z, W, C = mapper._to_arrays(fham, gammas)
    inv_l1 = 1.0 / float(np.sum(C))
    inv_m = mapper.alpha_avg / float(len(C))
    coeff_w = C * inv_l1 + inv_m
    base_score = float(np.dot(W, coeff_w))

    xb = [(X >> np.uint64(q)) & np.uint64(1) for q in range(n)]
    zb = [(Z >> np.uint64(q)) & np.uint64(1) for q in range(n)]
    act = [xb[q] | zb[q] for q in range(n)]

    for _ in range(10):
        pair = sorted(int(x) for x in rng.choice(n, size=2, replace=False))
        a, b = pair[0], pair[1]
        xa, za, aa = xb[a], zb[a], act[a]
        x_b, z_b, ab = xb[b], zb[b], act[b]
        old_ab = (aa + ab).astype(np.int8)
        za_s = za ^ xa
        zb_s = z_b ^ x_b
        nxb1 = x_b ^ xa

        move_specs = [
            ("CNOT",     float(np.dot((((xa | (za ^ z_b)) + (nxb1 | z_b)).astype(np.int8) - old_ab), coeff_w)),
             apply_cnot(gammas, a, b)),
            ("CZ",       float(np.dot((((xa | (za ^ x_b)) + (x_b | (z_b ^ xa))).astype(np.int8) - old_ab), coeff_w)),
             apply_cz(gammas, a, b)),
            ("S_CNOT",   float(np.dot((((xa | (za ^ zb_s)) + (nxb1 | zb_s)).astype(np.int8) - old_ab), coeff_w)),
             apply_cnot(apply_s_gate(gammas, b), a, b)),
            ("H_CNOT",   float(np.dot((((za | (xa ^ z_b)) + ((x_b ^ za) | z_b)).astype(np.int8) - old_ab), coeff_w)),
             apply_cnot(apply_hadamard(gammas, a), a, b)),
            ("HS_CNOT",  float(np.dot((((za | (xa ^ zb_s)) + ((x_b ^ za) | zb_s)).astype(np.int8) - old_ab), coeff_w)),
             apply_cnot(apply_s_gate(apply_hadamard(gammas, a), b), a, b)),
            ("SHS_CNOT", float(np.dot((((za_s | (xa ^ zb_s)) + ((x_b ^ za_s) | zb_s)).astype(np.int8) - old_ab), coeff_w)),
             apply_cnot(apply_s_gate(apply_hadamard(apply_s_gate(gammas, a), a), b), a, b)),
        ]
        for _, pred_delta, new_g in move_specs:
            _, _, W_new, C_new = mapper._to_arrays(fham, new_g)
            exact_score = mapper._score_arrays(W_new, C_new)
            assert abs((base_score + pred_delta) - exact_score) < 1e-10


def test_hf_entanglement_o_n2_matches_complement_rank_formula():
    """Verify O(n^2) rank(C_q)-1 exactly equals Fattal complement rank(C_{\\setminus q})-(n-1)."""
    def gf2_rank(A: np.ndarray) -> int:
        A = A.copy()
        r = 0
        for c in range(A.shape[1]):
            piv = next((i for i in range(r, A.shape[0]) if A[i, c]), None)
            if piv is None:
                continue
            A[[r, piv]] = A[[piv, r]]
            for i in range(A.shape[0]):
                if i != r and A[i, c]:
                    A[i] ^= A[r]
            r += 1
        return r

    for mp in [jkmn_ternary_tree(12, sibling_paired=False), jkmn_ternary_tree(12, sibling_paired=True), bravyi_kitaev(8)]:
        n = mp.n_qubits
        C = np.zeros((n, 2 * n), dtype=np.uint8)
        for p in range(n):
            g0, g1 = mp.gammas[2 * p], mp.gammas[2 * p + 1]
            xm, zm, _ = pauli_mul(g0[0], g0[1], g0[2], g1[0], g1[1], g1[2])
            for q in range(n):
                C[p, q] = (xm >> q) & 1
                C[p, n + q] = (zm >> q) & 1
        comp_ent = sum(gf2_rank(C[:, [c for c in range(2 * n) if c != q and c != n + q]]) - (n - 1) for q in range(n))
        assert hf_entanglement_bits(mp).sum_single_qubit_entropies_bits == comp_ent


def test_hf_entanglement_bits_jkmn_standard_vs_sibling_paired():
    """Verify O(n^2) F_2 rank analyzer detects S=2 on standard 12q JKMN and S=0 on sibling-paired JKMN."""
    jk12_std = jkmn_ternary_tree(12, sibling_paired=False)
    res_std = hf_entanglement_bits(jk12_std)
    assert res_std.is_computational_basis is False
    assert res_std.is_product_state is False
    assert res_std.sum_single_qubit_entropies_bits == 2

    jk12_sib = jkmn_ternary_tree(12, sibling_paired=True)
    res_sib = hf_entanglement_bits(jk12_sib)
    assert res_sib.is_product_state is True
    assert res_sib.sum_single_qubit_entropies_bits == 0


def test_jw_fiedler_2q_edge_case_and_degenerate_determinism():
    h1_so = np.array([[-1.0, 0.0], [0.0, -0.5]], dtype=np.float64)
    h2_so = np.zeros((2, 2, 2, 2), dtype=np.float64)
    fham2 = FermionHamiltonian.from_spin_orbital_integrals(h1_so, h2_so, ecore=0.2, nelec=1, name="2q")
    mp = jw_fiedler(fham2)
    assert verify_majorana_algebra(mp.gammas, 2)
    assert abs(mp.hf_energy_analytic(fham2) - jordan_wigner(2).hf_energy_analytic(fham2)) < 1e-12


def test_deterministic_seeding_and_unrounded_metrics_qwc():
    fham = _make_synthetic_8q()
    m1 = HAATTCSMapper(preserve_comp_hf=False, seed=42).optimize(fham)
    m2 = HAATTCSMapper(preserve_comp_hf=False, seed=42).optimize(fham)
    assert m1.gammas == m2.gammas
    qham = m1.map_hamiltonian(fham)
    met_with = compute_hamiltonian_metrics(qham, compute_qwc=True)
    met_no = compute_hamiltonian_metrics(qham, compute_qwc=False)
    assert met_with["qwc_measurement_groups"] >= 1
    assert met_no["qwc_measurement_groups"] is None
    assert met_with["l1_weighted_pauli_weight"] == met_no["l1_weighted_pauli_weight"]
    assert 0.0 <= met_with["pure_z_l1_fraction"] <= 1.0


def test_local_clifford_span_preserves_locality_and_hf0():
    fham = _make_synthetic_8q()
    mp = HAATTCSMapper(local_clifford_span=2, preserve_comp_hf=True).optimize(fham)
    res = hf_entanglement_bits(mp)
    assert res.is_computational_basis and res.is_product_state and res.sum_single_qubit_entropies_bits == 0
    assert abs(mp.hf_energy_analytic(fham) - jordan_wigner(8).hf_energy_analytic(fham)) < 1e-11


def test_qubit_limit_and_mismatch_errors():
    fham = _make_h2_sto3g_4q()
    with pytest.raises(ValueError):
        jordan_wigner(6).map_hamiltonian(fham)
    fake_big = FermionHamiltonian(n_qubits=64, nelec=2, ecore=0.0, majorana_terms={(): 0.0})
    with pytest.raises(ValueError):
        HAATTCSMapper().optimize(fake_big)
    with pytest.raises(ValueError):
        jordan_wigner(4).hf_energy_analytic(FermionHamiltonian(4, 99, 0.0, {(): 0.0}))


# ---------------------------------------------------------------------------
# 3. Qiskit 2.x Adapter Tests (skipped cleanly if qiskit not installed)
# ---------------------------------------------------------------------------
def test_qiskit_hf_zero_cz_and_entangled_fallback_energy_verified():
    """Verify both 0-CZ product HF and entangled fallback reproduce exact HF energy via StatevectorEstimator."""
    qiskit = pytest.importorskip("qiskit")
    from qiskit.primitives import StatevectorEstimator

    fham = _make_synthetic_8q()
    opt = HAATTCSMapper(preserve_comp_hf=True).optimize(fham)
    qc_hf = qiskit.transpile(hf_state_circuit(opt, fham.nelec), basis_gates=["cz", "rz", "sx", "x"], optimization_level=3)
    assert qc_hf.count_ops().get("cz", 0) == 0
    H_qk = to_qiskit_sparse_pauli_op(opt, fham)
    e_qk = float(StatevectorEstimator().run([(qc_hf, H_qk)]).result()[0].data.evs)
    assert abs(e_qk - opt.hf_energy_analytic(fham)) < 1e-10

    with pytest.raises(ValueError):
        hf_state_circuit(opt, 99)

    # Entangled 12q JKMN fallback: verify BOTH >0 CZ AND exact HF energy on a 12q Hamiltonian!
    jk12 = jkmn_ternary_tree(12, sibling_paired=False)
    h1_12 = np.diag([-2.0, -1.5, -1.0, -0.5, 0.2, 0.7])
    h2_12 = np.zeros((6, 6, 6, 6), dtype=np.float64)
    for p in range(6):
        h2_12[p, p, p, p] = 0.4
    fham12 = FermionHamiltonian.from_spatial_integrals(h1_12, h2_12, ecore=1.0, nelec=6, name="diag_12q")
    qc_ent_raw = hf_state_circuit(jk12, 6)
    qc_ent = qiskit.transpile(
        qc_ent_raw,
        basis_gates=["cz", "rz", "sx", "x"],
        optimization_level=3,
        layout_method="trivial",
    )
    assert qc_ent.count_ops().get("cz", 0) > 0
    H_jk12 = to_qiskit_sparse_pauli_op(jk12, fham12)
    e_ent_raw = float(StatevectorEstimator().run([(qc_ent_raw, H_jk12)]).result()[0].data.evs)
    assert abs(e_ent_raw - jk12.hf_energy_analytic(fham12)) < 1e-10
    H_jk12_laid = H_jk12.apply_layout(qc_ent.layout) if qc_ent.layout is not None else H_jk12
    e_ent = float(StatevectorEstimator().run([(qc_ent, H_jk12_laid)]).result()[0].data.evs)
    assert abs(e_ent - jk12.hf_energy_analytic(fham12)) < 1e-10


def test_qiskit_trotter_circuit_matches_exact_product_unitary_and_mst_equivalence():
    """Verify exact sequential Pauli-exponential product unitary (where empty circuit fails!) and MST equivalence."""
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator

    fham = _make_h2_sto3g_4q()
    opt = HAATTCSMapper(preserve_comp_hf=True).optimize(fham)
    dt = 2.5  # Large step so empty circuit has tiny overlap (< 0.40)!

    qc_lin = trotter_circuit(opt, fham, dt=dt, top_k=None)
    edges_line = [(0, 1), (1, 2), (2, 3), (0, 3)]
    qc_mst = trotter_circuit(opt, fham, dt=dt, top_k=None, coupling_edges=edges_line)
    qc_top = trotter_circuit(opt, fham, dt=dt, top_k=4)
    assert qc_lin.num_qubits == 4
    assert qc_top.depth() <= qc_lin.depth()

    # Construct exact sequential product prod_k exp(-i c_k P_k dt) in the exact circuit ordering
    qham = opt.map_hamiltonian(fham)
    non_id = [(k, v) for k, v in qham.items() if k != (0, 0)]
    non_id.sort(key=lambda kv: (-abs(kv[1]), kv[0][0], kv[0][1]))
    U_prod = np.eye(16, dtype=np.complex128)
    for (px, pz), coeff in non_id:
        P_mat = _pauli_matrix(px, pz, hermitian_phase(px, pz), 4)
        U_term = np.cos(coeff * dt) * np.eye(16) - 1j * np.sin(coeff * dt) * P_mat
        U_prod = U_term @ U_prod

    U_lin = Operator(qc_lin).data
    U_mst = Operator(qc_mst).data
    # Confirm an empty circuit would decisively fail this test
    empty_overlap = abs(np.trace(np.eye(16).conj().T @ U_prod)) / 16.0
    assert empty_overlap < 0.75

    # Exact match to machine precision (up to global phase) for both linear and MST synthesis
    assert abs(np.trace(U_lin.conj().T @ U_prod)) / 16.0 > 1.0 - 1e-11
    assert abs(np.trace(U_mst.conj().T @ U_prod)) / 16.0 > 1.0 - 1e-11


# ---------------------------------------------------------------------------
# 4. PennyLane Adapter Test (numeric wire-order verification!)
# ---------------------------------------------------------------------------
def test_pennylane_adapter_exact_matrix_wire_order():
    """Verify PennyLane export matches exact full 16x16 matrix (catching any wire reversal!)."""
    fham = _make_h2_sto3g_4q()
    opt = HAATTCSMapper(preserve_comp_hf=True).optimize(fham)
    # Build reference matrix in PennyLane's wire-0-MSB tensor order directly from bitmasks
    pauli_map = {
        "I": np.eye(2, dtype=np.complex128),
        "X": np.array([[0, 1], [1, 0]], dtype=np.complex128),
        "Y": np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        "Z": np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    qham = opt.map_hamiltonian(fham)
    M_ref = np.zeros((16, 16), dtype=np.complex128)
    for (x, z), c in qham.items():
        op = np.array([[1.0]], dtype=np.complex128)
        for q in range(4):  # wire 0 = MSB in PennyLane
            xb, zb = (x >> q) & 1, (z >> q) & 1
            ch = "Y" if (xb and zb) else ("X" if xb else ("Z" if zb else "I"))
            op = np.kron(op, pauli_map[ch])
        M_ref += c * op

    # Always test explicit as_dict=True path
    pl_dict = to_pennylane_hamiltonian(opt, fham, as_dict=True)
    assert isinstance(pl_dict, dict) and pl_dict["n_wires"] == 4
    M_dict = np.zeros((16, 16), dtype=np.complex128)
    for c, w in zip(pl_dict["coeffs"], pl_dict["pauli_words"]):
        op = np.array([[1.0]], dtype=np.complex128)
        for ch in w:
            op = np.kron(op, pauli_map[ch])
        M_dict += c * op
    assert np.allclose(M_dict, M_ref, atol=1e-11)
    # Confirm reversing wires would fail full matrix comparison!
    M_rev = np.zeros((16, 16), dtype=np.complex128)
    for c, w in zip(pl_dict["coeffs"], pl_dict["pauli_words"]):
        op = np.array([[1.0]], dtype=np.complex128)
        for ch in reversed(w):
            op = np.kron(op, pauli_map[ch])
        M_rev += c * op
    assert not np.allclose(M_rev, M_ref, atol=1e-3)

    # Test native qml.Hamiltonian if installed, else verify clean ImportError
    try:
        import pennylane as qml
        pl_obj = to_pennylane_hamiltonian(opt, fham, as_dict=False)
        M_pl = qml.matrix(pl_obj, wire_order=list(range(4)))
        assert np.allclose(M_pl, M_ref, atol=1e-11)
    except ModuleNotFoundError:
        with pytest.raises(ImportError, match="PennyLane is required"):
            to_pennylane_hamiltonian(opt, fham, as_dict=False)


# ---------------------------------------------------------------------------
# 5. End-to-End PySCF + Qiskit Chemistry Test (skipped if pyscf missing)
# ---------------------------------------------------------------------------
def test_pyscf_h2o_end_to_end_beats_baselines():
    pyscf = pytest.importorskip("pyscf")
    pytest.importorskip("qiskit")
    from pyscf import gto, scf, mcscf, ao2mo

    mol = gto.M(atom="O 0 0 0; H 0 1.4 1.1; H 0 -1.4 1.1", basis="6-31g", verbose=0)
    mf = scf.RHF(mol).run()
    mc = mcscf.CASCI(mf, 5, 6).run()
    h1, ec = mc.get_h1eff()
    h2 = ao2mo.restore(1, mc.get_h2eff(), 5)
    fham = FermionHamiltonian.from_spatial_integrals(h1, h2, ec, 6, e_casci_ref=float(mc.e_tot), name="H2O_10q")

    jw_m = compute_hamiltonian_metrics(jordan_wigner(10).map_hamiltonian(fham))
    bk_m = compute_hamiltonian_metrics(bravyi_kitaev(10).map_hamiltonian(fham))
    jk_m = compute_hamiltonian_metrics(jkmn_ternary_tree(10).map_hamiltonian(fham))
    opt = HAATTCSMapper(preserve_comp_hf=True).optimize(fham)
    opt_m = compute_hamiltonian_metrics(opt.map_hamiltonian(fham))

    assert opt_m["l1_weighted_pauli_weight"] <= jw_m["l1_weighted_pauli_weight"]
    assert opt_m["l1_weighted_pauli_weight"] < bk_m["l1_weighted_pauli_weight"]
    assert opt_m["l1_weighted_pauli_weight"] < jk_m["l1_weighted_pauli_weight"]
    assert opt_m["trotter_1st_order_cnots"] < jw_m["trotter_1st_order_cnots"]
    H_opt = to_qiskit_sparse_pauli_op(opt, fham)
    assert abs(np.linalg.eigvalsh(H_opt.to_matrix())[0] - float(mc.e_tot)) < 1e-9


def test_bruteforce_two_qubit_clifford_group_proves_5_and_9_class_completeness():
    """Exhaustive BFS enumeration of all 720 2-qubit symplectic Cliffords (Sp(4, F_2))
    and its complete Hadamard-free monomial subgroup proves Proposition 1 by computer check:
    strictly 9 distinct nontrivial weight profiles in Cl_2 and strictly 5 in G_comp."""
    from collections import deque

    def _apply_gen(state, gen_name):
        # state is tuple of 4 (x, z) images of (X0, Z0, X1, Z1)
        g = [(x, z, 0) for x, z in state]
        if gen_name == "H0":
            out = apply_hadamard(g, 0)
        elif gen_name == "H1":
            out = apply_hadamard(g, 1)
        elif gen_name == "S0":
            out = apply_s_gate(g, 0)
        elif gen_name == "S1":
            out = apply_s_gate(g, 1)
        elif gen_name == "CX01":
            out = apply_cnot(g, 0, 1)
        elif gen_name == "CX10":
            out = apply_cnot(g, 1, 0)
        else:
            out = apply_cz(g, 0, 1)
        return tuple((x, z) for x, z, _ in out)

    def _weight_profile(state):
        # Compute Pauli weights of all 16 2-qubit Paulis under symplectic image `state`
        # state = images of (X0, Z0, X1, Z1)
        prof = []
        for x in range(4):
            for z in range(4):
                rx = rz = 0
                if x & 1:
                    rx ^= state[0][0]; rz ^= state[0][1]
                if z & 1:
                    rx ^= state[1][0]; rz ^= state[1][1]
                if x & 2:
                    rx ^= state[2][0]; rz ^= state[2][1]
                if z & 2:
                    rx ^= state[3][0]; rz ^= state[3][1]
                prof.append(pauli_weight(rx, rz))
        return tuple(prof)

    def _bfs(gens):
        ident = ((1, 0), (0, 1), (2, 0), (0, 2))
        seen = {ident}
        q = deque([ident])
        while q:
            cur = q.popleft()
            for gn in gens:
                nxt = _apply_gen(cur, gn)
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        id_prof = _weight_profile(ident)
        nontriv = {_weight_profile(s) for s in seen} - {id_prof}
        return len(seen), nontriv

    n_sp4, full_profiles = _bfs(["H0", "H1", "S0", "S1", "CX01", "CX10"])
    assert n_sp4 == 720, f"|Sp(4, F_2)| must equal 720, got {n_sp4}"
    assert len(full_profiles) == 9, f"Expected strictly 9 entangling weight classes, got {len(full_profiles)}"

    n_mono, hf_profiles = _bfs(["S0", "S1", "CX01", "CX10", "CZ01"])
    assert n_mono == 48, f"Monomial symplectic subgroup has |GL(2,F2)|*|Sym_2(F2)| = 6*8 = 48 elements, got {n_mono}"
    assert len(hf_profiles) == 5, f"Expected strictly 5 Hadamard-free weight classes, got {len(hf_profiles)}"
    assert hf_profiles.issubset(full_profiles)


def test_input_validation_masks_integrals_and_mapper_params():
    """Verify strict validation of integrals, Majorana masks, and mapper parameters."""
    h1_ok = np.array([[-1.0, 0.1], [0.1, -0.5]])
    h2_ok = np.zeros((2, 2, 2, 2))
    # Asymmetric h1
    with pytest.raises(ValueError, match="symmetric"):
        FermionHamiltonian.from_spatial_integrals(np.array([[-1.0, 0.2], [0.0, -0.5]]), h2_ok, 0.0, 2)
    # Wrong shape
    with pytest.raises(ValueError, match="shape"):
        FermionHamiltonian.from_spatial_integrals(h1_ok, np.zeros((2, 2, 2, 3)), 0.0, 2)
    # Complex input
    with pytest.raises(ValueError, match="real-valued"):
        FermionHamiltonian.from_spatial_integrals(h1_ok + 0.1j * np.eye(2), h2_ok, 0.0, 2)
    # Out-of-range nelec
    with pytest.raises(ValueError, match="nelec"):
        FermionHamiltonian.from_spatial_integrals(h1_ok, h2_ok, 0.0, 5)
    # Spin-orbital validation
    with pytest.raises(ValueError, match="symmetric"):
        FermionHamiltonian.from_spin_orbital_integrals(np.array([[1.0, 0.3], [0.0, 1.0]]), np.zeros((2, 2, 2, 2)), 0.0, 1)
    with pytest.raises(ValueError, match="nelec"):
        FermionHamiltonian.from_spin_orbital_integrals(np.eye(2), np.zeros((2, 2, 2, 2)), 0.0, -1)
    # Majorana mask range check
    bad_gammas = [(1 << 4, 0, 0), (0, 1, 0), (2, 0, 0), (0, 2, 0)]
    with pytest.raises(ValueError, match="exceeds 2-qubit range"):
        FermionMapping("bad", 2, bad_gammas)
    # Mapper parameter checks
    with pytest.raises(ValueError, match="alpha_avg"):
        HAATTCSMapper(alpha_avg=-0.1)
    with pytest.raises(ValueError, match="max_clifford_moves"):
        HAATTCSMapper(max_clifford_moves=-1)
    with pytest.raises(ValueError, match="local_clifford_span"):
        HAATTCSMapper(local_clifford_span=0)
    with pytest.raises(ValueError, match="n_rsd_restarts"):
        HAATTCSMapper(n_rsd_restarts=-1)


def test_reduced_cz_graph_state_hf_synthesis():
    """Verify reduced-CZ graph-state synthesis emits 1 CZ for Bell pair (S_HF=2) and 2 CZ for 3-qubit GHZ (S_HF=3)."""
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector, Pauli
    from ha_att_cs.symplectic import pauli_to_str

    # 1. Bell pair (S_HF = 2) on 12-qubit JKMN-Balanced -> 1 CZ
    mp12 = jkmn_ternary_tree(12, sibling_paired=False)
    assert hf_entanglement_bits(mp12).sum_single_qubit_entropies_bits == 2
    qc12 = qiskit.transpile(hf_state_circuit(mp12, 6), basis_gates=["cz", "rz", "sx", "x"], optimization_level=3)
    assert qc12.count_ops().get("cz", 0) == 1
    sv = Statevector.from_instruction(qc12)
    for p in range(12):
        g0, g1 = mp12.gammas[2 * p], mp12.gammas[2 * p + 1]
        xm, zm, pm = pauli_mul(g0[0], g0[1], g0[2], g1[0], g1[1], g1[2])
        pm = (pm + 1) & 3
        p_h = (xm & zm).bit_count() & 3
        sgn = 1.0 if ((pm - p_h) & 3) == 0 else -1.0
        expv = float(np.real(sv.expectation_value(Pauli(pauli_to_str(xm, zm, 12, reverse=True))))) * sgn
        assert abs(expv - (1.0 if p < 6 else -1.0)) < 1e-10

    # 2. 3-qubit GHZ state (S_HF = 3) on 24-qubit JKMN-Balanced -> 2 CZ + exact StabilizerState verification
    from qiskit.quantum_info import StabilizerState
    mp24 = jkmn_ternary_tree(24, sibling_paired=False)
    assert hf_entanglement_bits(mp24).sum_single_qubit_entropies_bits == 3
    qc24 = qiskit.transpile(hf_state_circuit(mp24, 10), basis_gates=["cz", "rz", "sx", "x"], optimization_level=3)
    assert qc24.count_ops().get("cz", 0) == 2
    st24 = StabilizerState(hf_state_circuit(mp24, 10))
    for p in range(24):
        g0, g1 = mp24.gammas[2 * p], mp24.gammas[2 * p + 1]
        xm, zm, pm = pauli_mul(g0[0], g0[1], g0[2], g1[0], g1[1], g1[2])
        pm = (pm + 1) & 3
        p_h = (xm & zm).bit_count() & 3
        sgn = 1.0 if ((pm - p_h) & 3) == 0 else -1.0
        expv = float(np.real(st24.expectation_value(Pauli(pauli_to_str(xm, zm, 24, reverse=True))))) * sgn
        assert abs(expv - (1.0 if p < 10 else -1.0)) < 1e-10


def test_z2_tapering_preserves_exact_fci_and_hf_energy():
    """Verify exact Z2 symmetry tapering reduces H2 (4->1q) and synthetic 8q with exact energy match."""
    qiskit = pytest.importorskip("qiskit")
    from ha_att_cs import taper_z2_symmetries, qham_to_sparse_pauli_op, HFCSMapper

    fham4 = _make_h2_sto3g_4q()
    e0_exact = float(np.linalg.eigvalsh(to_qiskit_sparse_pauli_op(jordan_wigner(4), fham4).to_matrix())[0])
    for mp in [jordan_wigner(4), bravyi_kitaev(4), HFCSMapper().optimize(fham4)]:
        tap = taper_z2_symmetries(mp, fham4)
        assert tap.n_qubits_tapered == 1
        assert abs(tap.e_ref_tapered - tap.e_ref_original) < 1e-10
        e0_tap = float(np.linalg.eigvalsh(qham_to_sparse_pauli_op(tap.tapered_qham, tap.n_qubits_tapered).to_matrix())[0])
        assert abs(e0_tap - e0_exact) < 1e-10

    fham8 = _make_synthetic_8q()
    mp8 = HFCSMapper().optimize(fham8)
    tap8 = taper_z2_symmetries(mp8, fham8)
    assert tap8.n_tapered >= 2
    assert abs(tap8.e_ref_tapered - tap8.e_ref_original) < 1e-10


def test_pauli_network_trotter_synthesis_and_cnot_cancellation():
    """Verify Pauli-network Trotter synthesis matches exact commuting exponentials and cancels CNOTs."""
    qiskit = pytest.importorskip("qiskit")
    from qiskit.quantum_info import Operator
    from ha_att_cs import pauli_network_cnot_count, HFCSMapper

    fham4 = _make_h2_sto3g_4q()
    mp = HFCSMapper().optimize(fham4)
    qham = mp.map_hamiltonian(fham4)
    # 1. Pure-Z commuting sub-Hamiltonian
    qham_diag = {k: v for k, v in qham.items() if k[0] == 0 and k != (0, 0)}
    qc_lin = trotter_circuit(None, dt=0.17, synthesis="linear", qham=qham_diag, n_qubits=4)
    qc_pn = trotter_circuit(None, dt=0.17, synthesis="pauli_network", qham=qham_diag, n_qubits=4)
    u_lin, u_pn = Operator(qc_lin).data, Operator(qc_pn).data
    assert abs(abs(np.trace(u_lin.conj().T @ u_pn)) / (2 ** 4) - 1.0) < 1e-10

    # 2. Non-diagonal mutually commuting X/Y QWC block (verifies shared H/S basis cancellation + CNOT cancellation!)
    qham_nondiag_qwc = {
        (0b0011, 0b0000): 0.31,   # X0 X1
        (0b0111, 0b0100): -0.22,  # X0 X1 Y2
        (0b1111, 0b0100): 0.19,   # X0 X1 Y2 X3
        (0b1100, 0b0100): -0.14,  # Y2 X3
    }
    qc_nd_lin = trotter_circuit(None, dt=0.23, synthesis="linear", qham=qham_nondiag_qwc, n_qubits=4)
    qc_nd_pn = trotter_circuit(None, dt=0.23, synthesis="pauli_network", qham=qham_nondiag_qwc, n_qubits=4)
    u_nd_lin, u_nd_pn = Operator(qc_nd_lin).data, Operator(qc_nd_pn).data
    assert abs(abs(np.trace(u_nd_lin.conj().T @ u_nd_pn)) / (2 ** 4) - 1.0) < 1e-10

    # 3. Full Pauli-network CNOT count never exceeds naive sequential CNOT count
    met = compute_hamiltonian_metrics(qham, compute_qwc=False)
    assert pauli_network_cnot_count(qham) <= met["trotter_1st_order_cnots"]


def test_hatt_official_golden_upstream_ecba157():
    """Verify exact Majorana Pauli strings (up to global Hermitian sign) against committed hattmapper@ecba157 fixtures."""
    import json
    from pathlib import Path
    from ha_att_cs import FermionHamiltonian, hatt_official
    from ha_att_cs.symplectic import pauli_to_str

    golden_path = Path(__file__).resolve().parent / "golden_hatt_ecba157.json"
    golden = json.loads(golden_path.read_text())
    assert len(golden["systems"]) >= 4
    for sname, sdata in golden["systems"].items():
        terms = {tuple(t): 1.0 for t in sdata["majorana_terms"]}
        fham = FermionHamiltonian(
            n_qubits=sdata["n_qubits"],
            nelec=sdata["nelec"],
            ecore=0.0,
            majorana_terms=terms,
            name=sname,
        )
        mp = hatt_official(fham, weighted=False)
        got = [pauli_to_str(x, z, sdata["n_qubits"], reverse=False) for (x, z, _) in mp.gammas]
        assert got == sdata["expected_majorana_paulis_lsb"], f"Upstream HATT mismatch on {sname}"


def test_hatt_official_yu_sa_and_hfcs_hybrid_guarantees():
    """Verify exact official HATT, Yu-SA, standalone RSD, and hybrid HFCSMapper >= greedy guarantee."""
    from ha_att_cs import hatt_official, yu_simulated_annealing, standalone_rsd, HFCSMapper

    fham8 = _make_synthetic_8q()
    e_ref = jordan_wigner(8).hf_energy_analytic(fham8)

    mp_hatt = hatt_official(fham8)
    assert abs(mp_hatt.hf_energy_analytic(fham8) - e_ref) < 1e-10

    mp_yu = yu_simulated_annealing(fham8, n_steps=300, n_restarts=1, preserve_comp_hf=False, seed=42)
    assert abs(mp_yu.hf_energy_analytic(fham8) - e_ref) < 1e-10

    mp_rsd = standalone_rsd(fham8, n_probes_per_seed=150, seed=42)
    assert hf_entanglement_bits(mp_rsd).is_computational_basis
    assert abs(mp_rsd.hf_energy_analytic(fham8) - e_ref) < 1e-10

    mp_greedy = HFCSMapper(n_rsd_restarts=0).optimize(fham8)
    mp_hybrid = HFCSMapper(n_rsd_restarts=5).optimize(fham8)
    assert hf_entanglement_bits(mp_hybrid).is_computational_basis
    assert hf_entanglement_bits(mp_hybrid).sum_single_qubit_entropies_bits == 0
    assert abs(mp_hybrid.hf_energy_analytic(fham8) - e_ref) < 1e-10
    assert mp_hybrid.metadata["objective_score"] <= mp_greedy.metadata["objective_score"] + 1e-12
    assert "ref_energy_err_ha" in mp_hybrid.metadata
    assert mp_hybrid.metadata["ref_energy_err_ha"] < 1e-10


def test_5seed_sweep_cli_help_and_non_overwriting_defaults():
    """Smoke-test that run_v3_stochastic_5seed_sweep.py imports cleanly and defaults to non-overwriting outputs."""
    pytest.importorskip("scipy")
    pytest.importorskip("qiskit")
    from pathlib import Path
    import subprocess
    import sys

    script = Path(__file__).resolve().parent.parent / "benchmarks" / "run_v3_stochastic_5seed_sweep.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"5-seed sweep CLI failed: {proc.stderr}"
    assert "--out-comp-json" in proc.stdout and "--out-aer-json" in proc.stdout
    src = script.read_text()
    assert 'default=HERE / "reproduced_v3_comprehensive_benchmarks.json"' in src
    assert 'default=HERE / "reproduced_v3_routed_noise_and_qdrift.json"' in src


def test_five_hadamard_free_classes_exact_weight1_support_preservation():
    """Verify Proposition 1 / Fig. 2a exact weight-1 support-preservation pairs over all 16 two-qubit Paulis."""
    def _w(x, z):
        return (x | z).bit_count()

    def _run(mv, m):
        if mv == "CNOT_ab":
            return apply_cnot([m], 0, 1)[0]
        if mv == "CNOT_ba":
            return apply_cnot([m], 1, 0)[0]
        if mv == "CZ":
            return apply_cz([m], 0, 1)[0]
        if mv == "SCNOT_ab":
            return apply_cnot(apply_s_gate([m], 1), 0, 1)[0]
        return apply_cnot(apply_s_gate([m], 0), 1, 0)[0]

    expected_w1_pairs = {
        "CNOT_ab": ("ZI", "IX"),
        "CNOT_ba": ("XI", "IZ"),
        "CZ": ("ZI", "IZ"),
        "SCNOT_ab": ("ZI", "IY"),
        "SCNOT_ba": ("YI", "IZ"),
    }
    for mv, expected in expected_w1_pairs.items():
        preserved = []
        for xa in (0, 1):
            for za in (0, 1):
                for xb in (0, 1):
                    for zb in (0, 1):
                        x = xa | (xb << 1)
                        z = za | (zb << 1)
                        if _w(x, z) == 1:
                            nx, nz, _ = _run(mv, (x, z, 0))
                            if _w(nx, nz) == 1:
                                preserved.append(pauli_to_str(x, z, 2))
        assert set(preserved) == set(expected), f"{mv}: got {preserved}, expected {expected}"


def test_aer_5seed_and_tket_cli_help_and_non_overwriting_defaults():
    """Smoke-test that run_v3_aer_5seed_and_tket.py imports cleanly and defaults to non-overwriting outputs."""
    pytest.importorskip("scipy")
    pytest.importorskip("qiskit")
    from pathlib import Path
    import subprocess
    import sys

    script = Path(__file__).resolve().parent.parent / "benchmarks" / "run_v3_aer_5seed_and_tket.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"aer/tket CLI failed: {proc.stderr}"
    assert "--out-aer" in proc.stdout and "--out-tket" in proc.stdout
    src = script.read_text()
    assert 'default=DATA / "reproduced_v3_routed_noise_and_qdrift.json"' in src
    assert 'default=DATA / "reproduced_v3_tket_pauli_network.json"' in src


def test_v034_checks_cli_help_and_non_overwriting_defaults():
    """Smoke-test that run_v3_v034_checks.py imports cleanly and defaults to non-overwriting outputs."""
    pytest.importorskip("scipy")
    pytest.importorskip("qiskit")
    from pathlib import Path
    import subprocess
    import sys

    script = Path(__file__).resolve().parent.parent / "benchmarks" / "run_v3_v034_checks.py"
    proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"v0.3.4 checks CLI failed: {proc.stderr}"
    assert "--out-comp" in proc.stdout and "--out-tket" in proc.stdout
    src = script.read_text()
    assert 'default=DATA / "reproduced_v3_comprehensive_benchmarks.json"' in src
    assert 'default=DATA / "reproduced_v3_tket_pauli_network.json"' in src


def test_tuna9_live_hardware_archive_and_non_overwriting_defaults():
    """Verify archived QuTech Tuna-9 live superconducting dataset schema, 70 full histograms, analysis script, and non-overwriting CLI."""
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent / "benchmarks"
    data_path = root / "data" / "v3_tuna9_live_hardware.json"
    doc = json.loads(data_path.read_text())
    assert doc["schema_version"] == "3.6-live-tuna9"
    assert doc["backend"] == "Tuna-9"
    assert doc["physical_qubits"] == [0, 1, 2, 3, 4, 5, 6, 8]
    assert doc["excluded_qubit"] == 7
    assert doc["n_trajectories"] == 12
    assert len(doc["trajectories"]) == 12
    assert set(doc["calibration_batches"].keys()) == {"cal_pre", "cal_post"}
    # Confirm all 70 hardware jobs carry distinct live Quantum Inspire job IDs and complete 4,096-shot histograms
    all_recs = (
        doc["calibration_batches"]["cal_pre"]["records"]
        + [r for tr in doc["trajectories"] for r in tr["records"]]
        + doc["calibration_batches"]["cal_post"]["records"]
    )
    assert len(all_recs) == 70
    assert len({r["job_id"] for r in all_recs}) == 70
    for r in all_recs:
        assert r["shots"] == 4096
        fc = r["full_counts"]
        assert isinstance(fc, dict) and sum(fc.values()) == 4096
        assert fc.get(r["target"], 0) == r["target_hits"]
    # Confirm archived diagnostics match reproducible analysis script
    diag = doc["diagnostics"]
    assert diag["within_batch_correlation"]["n_negative"] == 12
    assert diag["per_qubit_marginal_error"]["Q0"]["circuits_single_flip_gt_target"] == 23
    assert abs(diag["posthoc_q0_ignored_raw"]["paired_hfcs_vs"]["Bravyi-Kitaev"]["ratio_a_over_b"] - 1.709) < 0.01
    # Confirm non-overwriting CLI defaults and zero personal paths
    run_src = (root / "run_v3_tuna9_live_hardware.py").read_text()
    fig_src = (root / "generate_tuna9_figure.py").read_text()
    ana_src = (root / "analyze_v3_tuna9_hardware.py").read_text()
    assert "reproduced_v3_tuna9_live_hardware.json" in run_src
    assert "reproduced_tuna9_figures" in fig_src
    assert "/Users/" not in run_src and "/Users/" not in fig_src and "/Users/" not in ana_src


