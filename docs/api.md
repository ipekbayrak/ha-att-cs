# `ha-att-cs` (v0.3.3) API Reference

## Conventions

- **Spin-orbital ordering:** Interleaved `(0a, 0b, 1a, 1b, ...)` (even = $\alpha$, odd = $\beta$) in `FermionHamiltonian.from_spatial_integrals` and `jw_fiedler(..., pair_spin=True)`.
- **Reference determinant:** First `nelec` spin-orbitals `0 .. nelec - 1` occupied.
- **Two-electron tensors:**
  - `from_spatial_integrals(h1, h2, ecore, nelec)`: real symmetric `h1` and real chemist-notation `h2` `(pq|rs)` (applies `0.5` factor internally; validates real dtype, shapes, Hermiticity, and `0 <= nelec <= 2 * n_orb`).
  - `from_spin_orbital_integrals(h1_so, h2_so, ecore, nelec)`: real symmetric `h1_so` and pre-scaled real physicist-notation `h2_so` (no implicit `0.5`).
- **Majorana operators:** $\gamma_{2j} = a_j + a_j^\dagger$, $\gamma_{2j+1} = i(a_j^\dagger - a_j)$.
- **Bitmasks & phase:** Qubit `0` is LSB of `(x_mask, z_mask)` with exact 4-valued phase $i^p \in \{\pm 1, \pm i\}$ ($p \in \mathbb{Z}_4$). Vectorized `uint64` path supports $n \le 63$ qubits (bit 63 reserved for safe Python–NumPy shifts).

---

## `ha_att_cs.mapper`

### `FermionHamiltonian` & `FermionMapping`
- `FermionHamiltonian.from_spatial_integrals(h1_spatial, h2_spatial, ecore, nelec, e_hf_ref=None, e_casci_ref=None, name="molecule", tol=1e-12)`
- `FermionHamiltonian.from_spin_orbital_integrals(h1_so, h2_so, ecore, nelec, e_hf_ref=None, e_casci_ref=None, name="molecule", tol=1e-12)`
- `mapping.map_hamiltonian(fham) -> Dict[Tuple[int, int], float]`
- `mapping.hf_energy_analytic(fham) -> float` — exact $O(Mn)$ stabilizer reference energy without $2^n$ statevectors.

### Standard Encodings, Upstream Baselines & Search Heuristics
- `jordan_wigner(n: int) -> FermionMapping`
- `jw_fiedler(fham: FermionHamiltonian, pair_spin: bool = True) -> FermionMapping` — canonicalized spectral Fiedler ordering.
- `parity_mapping(n: int) -> FermionMapping`
- `bravyi_kitaev(n: int) -> FermionMapping`
- `jkmn_ternary_tree(n: int, sibling_paired: bool = False) -> FermionMapping`
- `asymmetric_ternary_tree(fham, alpha_avg=0.35, n_random_trees=16, seed=42) -> FermionMapping`
- `hatt_official(fham, weighted=False) -> FermionMapping` — upstream HATT (`acasta-yhliu/hattmapper@ecba157`, verified against committed golden fixtures in `tests/golden_hatt_ecba157.json`: exact Pauli strings up to global Hermitian sign across 4 systems from 4–12q; `weighted=True` weights terms by $|c_k|$).
- `yu_simulated_annealing(fham, n_steps=None, n_restarts=3, t_init=0.12, t_final=1e-4, alpha_avg=None, preserve_comp_hf=False, seed=42) -> FermionMapping` — multi-restart Metropolis SA scaling quadratically (`max(5000, 30 * n^2)` steps/restart) on unweighted $\bar{w}_{\mathrm{avg}}$ (`alpha_avg=None`) or composite $\mathcal{L}$ (`alpha_avg=0.35`).
- `standalone_rsd(fham, alpha_avg=0.35, preserve_comp_hf=True, n_probes_per_seed=None, seed=42) -> FermionMapping` — standalone 2-qubit randomized pair descent across `{JW-Fiedler, JW, BK}` without full-system greedy polish.

### `HFCSMapper` (alias `HAATTCSMapper`)
Multi-restart Hadamard-free Clifford-symplectic optimizer ($O(n^2 M)$ per greedy step, $n \le 63$).
- `HFCSMapper(alpha_avg=0.35, use_clifford=True, max_clifford_moves=64, max_clifford_passes=None, n_random_trees=16, local_clifford_span=None, preserve_comp_hf=True, allow_s_cnot=True, n_rsd_restarts=5, seed=42)`
- `mapper.optimize(fham) -> FermionMapping`
  - Default (`preserve_comp_hf=True, n_rsd_restarts=5`) runs deterministic steepest descent from `{JW-Fiedler, JW, BK}` plus 5 fixed-seed 2-qubit randomized pair-descent restarts with full-system greedy polish inside the complete 5-class Hadamard-free move set (`CNOT`, `CZ`, `S(target)-CNOT`), guaranteeing 0 HF-CZ (Proposition 1).
  - `n_rsd_restarts=0` selects single-pass steepest descent only (`Greedy-Only`).
  - `local_clifford_span=2` restricts pairs to `|a - b| <= 2` from `{JW-Fiedler, JW}` with `n_rsd_restarts=0` for sub-second prototyping.
  - `preserve_comp_hf=False` enables Stage-1 asymmetric ternary trees and all 9 unrestricted two-qubit Clifford weight classes.

### `compute_hamiltonian_metrics`
- `compute_hamiltonian_metrics(qham, compute_qwc=True) -> Dict` — unrounded $\bar{w}_{L_1}$, $\bar{w}_{\mathrm{avg}}$, max weight, first-order Trotter CNOTs, qDRIFT expected CNOTs, $L_1$ norm, pure-$Z$ $L_1$ fraction, and greedy QWC groups.

---

## `ha_att_cs.tapering`
- `TaperingResult` — dataclass storing original/tapered qubit counts, tapered indices, sector eigenvalues, tapered `qham`, and original/tapered reference energies.
- `taper_z2_symmetries(mapping, fham) -> TaperingResult` — exact Bravyi et al. (2017) $\mathbb{Z}_2$ qubit tapering with verified reference-energy invariance (`|E_ref_tapered - E_ref_orig| < 1e-9`).

---

## `ha_att_cs.qiskit_adapter`
- `HFEntanglementResult(is_computational_basis, is_product_state, sum_single_qubit_entropies_bits)`
- `hf_entanglement_bits(mapping) -> HFEntanglementResult` — exact $O(n^2)$ local-rank stabilizer entanglement analysis.
- `hf_state_circuit(mapping, nelec) -> QuantumCircuit` — 0 CZ for product states; reduced-CZ canonical graph-state synthesis over $\mathbb{F}_2$ on any entangled core (1 CZ on Bell pairs, 2 CZ on 3-qubit GHZ; does not exhaustively search local-complementation orbits on $\ge 4$-qubit cores).
- `to_qiskit_sparse_pauli_op(mapping, fham) -> SparsePauliOp` & `qham_to_sparse_pauli_op(qham, n_qubits) -> SparsePauliOp`
- `pauli_network_cnot_count(qham) -> int` — exact logical CNOT count after QWC-block shared-basis rotation and adjacent CNOT cancellation.
- `trotter_circuit(mapping, fham=None, dt=0.1, top_k=None, coupling_edges=None, initial_layout=None, synthesis="auto", qham=None, n_qubits=None) -> QuantumCircuit` — supports `"linear"`, `"mst"`, and `"pauli_network"` synthesis modes.

---

## `ha_att_cs.pennylane_adapter`
- `to_pennylane_hamiltonian(mapping, fham, as_dict=False)` — native `qml.Hamiltonian` (wire 0 = qubit 0) or `as_dict=True`.

---

## `ha_att_cs.symplectic`
Exact bit-packed Pauli arithmetic (`hermitian_phase`, `pauli_mul`, `pauli_weight`, `pauli_anticommutes`, `pauli_to_str`, `verify_majorana_algebra`) and sign-exact Heisenberg Clifford conjugations (`apply_cnot`, `apply_cz`, `apply_s_gate`, `apply_hadamard`).
