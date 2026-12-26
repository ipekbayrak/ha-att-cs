"""Exact Z2 qubit tapering (Bravyi et al., 2017) for mapped qubit Hamiltonians."""
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from .mapper import FermionHamiltonian, FermionMapping
from .symplectic import (
    pauli_mul,
    pauli_weight,
    apply_cnot,
    apply_cz,
    apply_hadamard,
    apply_s_gate,
)


@dataclass
class TaperingResult:
    """Result of exact Z2 symmetry tapering on a mapped qubit Hamiltonian."""
    n_qubits_original: int
    n_qubits_tapered: int
    n_tapered: int
    tapered_qubits: List[int]
    sector_eigenvalues: List[int]
    tapered_qham: Dict[Tuple[int, int], float]
    e_ref_original: float
    e_ref_tapered: float


def _gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Return a basis of the right nullspace of binary matrix ``mat`` over GF(2)."""
    m, cols = mat.shape
    A = mat.copy().astype(np.uint8) & 1
    pivots = []
    row = 0
    for c in range(cols):
        if row >= m:
            break
        nz = np.flatnonzero(A[row:, c])
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        # Eliminate above and below
        mask = A[:, c] == 1
        mask[row] = False
        A[mask] ^= A[row]
        pivots.append((row, c))
        row += 1

    pivot_cols = {c for _, c in pivots}
    free_cols = [c for c in range(cols) if c not in pivot_cols]
    basis = []
    for fc in free_cols:
        vec = np.zeros(cols, dtype=np.uint8)
        vec[fc] = 1
        for r, pc in pivots:
            if A[r, fc]:
                vec[pc] = 1
        basis.append(vec)
    return np.array(basis, dtype=np.uint8) if basis else np.zeros((0, cols), dtype=np.uint8)


def _eval_ref_eigenvalue(
    tx: int, tz: int, n: int, ref_pivots: List[Tuple[int, int, int, int]]
) -> int:
    """Evaluate exact eigenvalue (+1 or -1) of a reference-commuting Pauli (tx, tz) on |ref>."""
    rx, rz = tx, tz
    rp = (rx & rz).bit_count() & 3
    for col, bx, bz, bp in ref_pivots:
        bval = ((rx >> col) & 1) if col < n else ((rz >> (col - n)) & 1)
        if bval:
            rx, rz, rp = pauli_mul(rx, rz, rp, bx, bz, bp)
    if rx == 0 and rz == 0:
        if rp == 0:
            return 1
        if rp == 2:
            return -1
    raise ValueError("Z2 symmetry generator does not belong to the reference stabilizer group.")


def _build_ref_pivots(mapping: FermionMapping, nelec: int) -> List[Tuple[int, int, int, int]]:
    n = mapping.n_qubits
    pivots = []
    for p in range(n):
        g0, g1 = mapping.gammas[2 * p], mapping.gammas[2 * p + 1]
        xm, zm, pm = pauli_mul(g0[0], g0[1], g0[2], g1[0], g1[1], g1[2])
        pm = (pm + 1) & 3
        if p >= nelec:
            pm = (pm + 2) & 3
        vx, vz, vp = xm, zm, pm
        for col, bx, bz, bp in pivots:
            bit = ((vx >> col) & 1) if col < n else ((vz >> (col - n)) & 1)
            if bit:
                vx, vz, vp = pauli_mul(vx, vz, vp, bx, bz, bp)
        if vx:
            col = (vx & -vx).bit_length() - 1
        elif vz:
            col = n + (vz & -vz).bit_length() - 1
        else:
            raise ValueError("Dependent reference stabilizers.")
        pivots.append((col, vx, vz, vp))
    return pivots


def taper_z2_symmetries(mapping: FermionMapping, fham: FermionHamiltonian) -> TaperingResult:
    """Find all Z2 Pauli symmetries commuting with ``H`` and ``|ref>``, and taper redundant qubits.

    Implements Bravyi et al. (arXiv:1701.08213):
      1. Computes ``ker_{F_2}(E)`` where ``E = [H_Z | H_X]`` so ``(s_x, s_z)`` commutes with every term in ``H``.
      2. Selects a maximal independent subset of mutually commuting generators that also
         stabilize ``|ref>`` (up to ``+/-1`` sector sign).
      3. Constructs an exact Clifford conjugation ``U`` mapping each symmetry ``tau_i`` to a
         single-qubit ``X_{q_i}`` (or ``Z_{q_i}``) operator without mixing already-tapered qubits.
      4. Replaces ``Z_{q_i} -> +/-1`` in ``U H U^dagger``, removes the ``k`` tapered qubits,
         and verifies exact reference-energy invariance ``|E_ref_tapered - E_ref_orig| < 1e-10``.
    """
    n = mapping.n_qubits
    qham = mapping.map_hamiltonian(fham)
    e_ref_orig = mapping.hf_energy_analytic(fham)
    non_id = [(x, z) for (x, z) in qham.keys() if not (x == 0 and z == 0)]

    if not non_id:
        return TaperingResult(n, n, 0, [], [], dict(qham), e_ref_orig, e_ref_orig)

    # Symplectic commutation matrix E = [H_Z | H_X]: (s_x, s_z) commutes with H iff E @ [s_x; s_z] = 0 mod 2
    E = np.zeros((len(non_id), 2 * n), dtype=np.uint8)
    for r, (px, pz) in enumerate(non_id):
        for q in range(n):
            E[r, q] = (pz >> q) & 1
            E[r, n + q] = (px >> q) & 1

    null_basis = _gf2_nullspace(E)
    if len(null_basis) == 0:
        return TaperingResult(n, n, 0, [], [], dict(qham), e_ref_orig, e_ref_orig)

    ref_pivots = _build_ref_pivots(mapping, fham.nelec)

    # Filter to generators in the reference stabilizer group (+/-1 eigenvalue on |ref>)
    # and select a maximal mutually commuting independent subset (symmetries of H that stabilize |ref>
    # automatically commute with each other since the reference stabilizer group is abelian!).
    sym_list: List[Tuple[int, int, int]] = []  # (sx, sz, eig)
    for vec in null_basis:
        sx = sum(int(vec[q]) << q for q in range(n))
        sz = sum(int(vec[n + q]) << q for q in range(n))
        if sx == 0 and sz == 0:
            continue
        try:
            eig = _eval_ref_eigenvalue(sx, sz, n, ref_pivots)
        except ValueError:
            continue
        # Double-check mutual commutation with previously accepted generators
        if all((((sx & oz) ^ (sz & ox)).bit_count() & 1) == 0 for ox, oz, _ in sym_list):
            sym_list.append((sx, sz, eig))

    if not sym_list:
        return TaperingResult(n, n, 0, [], [], dict(qham), e_ref_orig, e_ref_orig)

    # Conjugate both the Majorana operators and symmetry generators by Cliffords so each
    # symmetry tau_i becomes +/- Z_{q_i} on a distinct qubit q_i (preserving earlier Z_{q_j}!).
    gammas = list(mapping.gammas)
    # Track symmetries as (x, z, p) where real Hermitian operator is i^p X^x Z^z with eigenvalue +1 on |ref>
    syms = []
    for sx, sz, eig in sym_list:
        p_h = (sx & sz).bit_count() & 3
        p = p_h if eig == 1 else ((p_h + 2) & 3)
        syms.append((sx, sz, p))

    def _apply_h(q: int):
        nonlocal gammas, syms
        gammas = apply_hadamard(gammas, q)
        syms = apply_hadamard(syms, q)

    def _apply_s(q: int):
        nonlocal gammas, syms
        gammas = apply_s_gate(gammas, q)
        syms = apply_s_gate(syms, q)

    def _apply_cx(ctrl: int, targ: int):
        nonlocal gammas, syms
        gammas = apply_cnot(gammas, ctrl, targ)
        syms = apply_cnot(syms, ctrl, targ)

    tapered_qubits: List[int] = []
    tapered_set = set()
    final_eigs: List[int] = []

    for idx in range(len(syms)):
        sx, sz, sp = syms[idx]
        # Reduce out any already-tapered qubits (they are pure Z_q on earlier symmetries!)
        for prev_i, pq in enumerate(tapered_qubits):
            if ((sz >> pq) & 1) and not ((sx >> pq) & 1):
                px, pz, pp = syms[prev_i]
                sx, sz, sp = pauli_mul(sx, sz, sp, px, pz, pp)
        syms[idx] = (sx, sz, sp)

        # Find all active untapered qubits in syms[idx]
        active = [q for q in range(n) if q not in tapered_set and (((sx >> q) & 1) or ((sz >> q) & 1))]
        if not active:
            continue

        # Convert every active qubit of syms[idx] to pure Z using local single-qubit Cliffords
        # (never touches already-tapered qubits!).
        for q in active:
            xb = (syms[idx][0] >> q) & 1
            zb = (syms[idx][1] >> q) & 1
            if xb == 1 and zb == 0:  # X -> Z via H
                _apply_h(q)
            elif xb == 1 and zb == 1:  # Y -> X via S, then X -> Z via H (S(Y) = -X; H(-X) = -Z)
                _apply_s(q)
                _apply_h(q)

        # Fold all Z factors onto pivot: CNOT(other, pivot) maps Z_other Z_pivot -> Z_pivot
        pivot = active[0]
        for other in active[1:]:
            _apply_cx(other, pivot)

        # Verify syms[idx] is now +/- Z_{pivot}
        fsx, fsz, fsp = syms[idx]
        assert fsx == 0 and fsz == (1 << pivot), f"Tapering reduction failed: {(fsx, fsz, fsp)}"
        eig_z = 1 if fsp == 0 else -1
        tapered_qubits.append(pivot)
        tapered_set.add(pivot)
        final_eigs.append(eig_z)

    # Map Hamiltonian under conjugated gammas (exact isospectral Clifford transformation)
    conj_map = FermionMapping(f"{mapping.name}_taper_conj", n, gammas)
    conj_qham = conj_map.map_hamiltonian(fham)

    # Drop tapered qubits (every term in conj_qham commutes with Z_q for q in tapered_qubits,
    # hence has x_q == 0 and z_q in {0, 1}; replace Z_q -> eig_z!)
    keep_qubits = [q for q in range(n) if q not in tapered_set]
    q_remap = {old_q: new_q for new_q, old_q in enumerate(keep_qubits)}
    taper_eig_map = dict(zip(tapered_qubits, final_eigs))

    tapered_qham: Dict[Tuple[int, int], float] = {}
    for (px, pz), coeff in conj_qham.items():
        sign = 1.0
        for tq, teig in taper_eig_map.items():
            if (px >> tq) & 1:
                raise ValueError(f"Term {(px, pz)} failed to commute with tapered Z_{tq}!")
            if (pz >> tq) & 1:
                sign *= float(teig)
        nx = 0
        nz = 0
        for old_q, new_q in q_remap.items():
            if (px >> old_q) & 1:
                nx |= (1 << new_q)
            if (pz >> old_q) & 1:
                nz |= (1 << new_q)
        tapered_qham[(nx, nz)] = tapered_qham.get((nx, nz), 0.0) + sign * coeff

    tapered_qham = {k: v for k, v in tapered_qham.items() if abs(v) > 1e-11}

    # Verify exact reference energy on tapered Hamiltonian using reduced stabilizers
    # Build reduced stabilizers on keep_qubits by substituting Z_tq -> teig
    conj_pivots = _build_ref_pivots(conj_map, fham.nelec)
    # Reduce conj_pivots to keep_qubits: any pivot that is purely on tapered qubits is dropped;
    # first substitute Z_tq -> teig in every stabilizer of conj_map
    n_tap = len(keep_qubits)
    red_pivots: List[Tuple[int, int, int, int]] = []
    for p_idx in range(n):
        g0, g1 = conj_map.gammas[2 * p_idx], conj_map.gammas[2 * p_idx + 1]
        xm, zm, pm = pauli_mul(g0[0], g0[1], g0[2], g1[0], g1[1], g1[2])
        pm = (pm + 1) & 3
        if p_idx >= fham.nelec:
            pm = (pm + 2) & 3
        # Skip if it has X on any tapered qubit (cannot happen since symmetries are in ref stab group!)
        rx, rz, rp = 0, 0, pm
        for tq, teig in taper_eig_map.items():
            assert ((xm >> tq) & 1) == 0
            if ((zm >> tq) & 1) and teig == -1:
                rp = (rp + 2) & 3
        for old_q, new_q in q_remap.items():
            if (xm >> old_q) & 1:
                rx |= (1 << new_q)
            if (zm >> old_q) & 1:
                rz |= (1 << new_q)
        for col, bx, bz, bp in red_pivots:
            bit = ((rx >> col) & 1) if col < n_tap else ((rz >> (col - n_tap)) & 1)
            if bit:
                rx, rz, rp = pauli_mul(rx, rz, rp, bx, bz, bp)
        if rx:
            col = (rx & -rx).bit_length() - 1
            red_pivots.append((col, rx, rz, rp))
        elif rz:
            col = n_tap + (rz & -rz).bit_length() - 1
            red_pivots.append((col, rx, rz, rp))

    e_ref_tap = 0.0
    for (px, pz), coeff in tapered_qham.items():
        if px == 0 and pz == 0:
            e_ref_tap += coeff
            continue
        rx, rz = px, pz
        rp = (rx & rz).bit_count() & 3
        for col, bx, bz, bp in red_pivots:
            bval = ((rx >> col) & 1) if col < n_tap else ((rz >> (col - n_tap)) & 1)
            if bval:
                rx, rz, rp = pauli_mul(rx, rz, rp, bx, bz, bp)
        if rx == 0 and rz == 0:
            if rp == 0:
                e_ref_tap += coeff
            elif rp == 2:
                e_ref_tap -= coeff

    if abs(e_ref_tap - e_ref_orig) > 1e-9:
        raise ValueError(f"Tapering reference energy mismatch: {e_ref_tap} vs {e_ref_orig}")

    return TaperingResult(
        n_qubits_original=n,
        n_qubits_tapered=n_tap,
        n_tapered=len(tapered_qubits),
        tapered_qubits=tapered_qubits,
        sector_eigenvalues=final_eigs,
        tapered_qham=tapered_qham,
        e_ref_original=e_ref_orig,
        e_ref_tapered=e_ref_tap,
    )
