"""
Core Fermion-to-Qubit Mapping Engine with Vectorized Clifford-Symplectic Optimization.

Implements
----------
- Standard literature encodings: Jordan-Wigner, Spectral JW-Fiedler (deterministic
  cross-platform Fiedler ordering), Parity, Bravyi-Kitaev, and Balanced JKMN
  Ternary Tree (standard depth-ordered and sibling-paired variants).
- Standalone Hamiltonian-Adaptive Asymmetric Ternary Tree (``asymmetric_ternary_tree``).
- Adaptive optimizer ``HAATTCSMapper``:
    * Default mode (``preserve_comp_hf=True``): starts from computational-basis
      encodings ``{JW-Fiedler, JW, BK}`` and applies steepest-descent two-qubit
      Clifford conjugation over the **complete 5-class Hadamard-free (monomial)
      Clifford move set** ``{CNOT, CZ, S(target)-CNOT}``, guaranteeing 0-CZ
      computational-basis reference-state preparation (Remark 1 & Proposition 1).
      Optional Stage-1 asymmetric ternary trees are disabled by default because
      ablations confirm default mode matches or outperforms tree-seeded search
      in less runtime.
    * Unrestricted mode (``preserve_comp_hf=False``): enables Stage-1 asymmetric
      ternary trees and all **9** non-redundant two-qubit Clifford weight classes.
- Exact ``O(M * n)`` stabilizer reference-energy verification without ``2^n``
  statevectors.

Conventions
-----------
- **Spin-orbital ordering:** Interleaved ``(0a, 0b, 1a, 1b, ...)`` (even indices
  spin-alpha, odd indices spin-beta) in ``from_spatial_integrals`` and
  ``jw_fiedler(..., pair_spin=True)``.
- **Reference determinant:** First ``nelec`` spin-orbitals ``0 .. nelec - 1``
  occupied (canonical ``|1...10...0>`` in Jordan-Wigner).
- **Majorana operators:** ``gamma_{2p} = a_p + a_p^dagger`` and
  ``gamma_{2p+1} = i (a_p^dagger - a_p)``, satisfying ``{gamma_j, gamma_k} = 2 delta_{jk} I``.
- **Qubit bitmask ordering:** Qubit ``0`` is the least significant bit (LSB) of
  integer bitmasks ``(x_mask, z_mask)`` (``pauli_to_str(..., reverse=True)``
  produces Qiskit's MSB-first string convention).
"""
import math
import random
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .symplectic import (
    Majorana,
    hermitian_phase,
    pauli_mul,
    pauli_weight,
    verify_majorana_algebra,
    apply_cnot,
    apply_cz,
    apply_hadamard,
    apply_s_gate,
)


@dataclass
class FermionHamiltonian:
    """Exact second-quantized fermionic Hamiltonian stored in Majorana form.

    Attributes
    ----------
    n_qubits : int
        Number of spin-orbitals (qubits).
    nelec : int
        Number of electrons in the active space (occupying spin-orbitals ``0 .. nelec - 1``).
    ecore : float
        Core / nuclear-repulsion constant energy shift (Ha).
    majorana_terms : dict
        Mapping from sorted tuples of Majorana indices to complex coefficients.
    e_hf_ref : float, optional
        Reference single-determinant energy (Ha).
    e_casci_ref : float, optional
        Reference exact active-space ground-state energy (Ha).
    name : str
        Human-readable label for the system.
    """
    n_qubits: int
    nelec: int
    ecore: float
    majorana_terms: Dict[Tuple[int, ...], complex]
    e_hf_ref: Optional[float] = None
    e_casci_ref: Optional[float] = None
    name: str = "molecule"

    @classmethod
    def from_spatial_integrals(
        cls,
        h1_spatial: np.ndarray,
        h2_spatial: np.ndarray,
        ecore: float,
        nelec: int,
        e_hf_ref: Optional[float] = None,
        e_casci_ref: Optional[float] = None,
        name: str = "molecule",
        tol: float = 1e-12,
    ) -> "FermionHamiltonian":
        """Build exact Majorana Hamiltonian from spatial MO integrals ``h1[j, k]`` and chemist ``(jk|lm)``.

        Maps spatial orbitals into interleaved spin-orbitals ``(0a, 0b, 1a, 1b, ...)``
        and applies the ``1/2`` two-body factor automatically so
        ``H = ecore + sum h1[j,k] a^dagger_{j,sig} a_{k,sig} + (1/2) sum (jk|lm) a^dagger_{j,sig} a^dagger_{l,tau} a_{m,tau} a_{k,sig}``.
        """
        h1_arr = np.asarray(h1_spatial)
        h2_arr = np.asarray(h2_spatial)
        if np.iscomplexobj(h1_arr) and np.max(np.abs(h1_arr.imag)) > 1e-12:
            raise ValueError("h1_spatial must be real-valued.")
        if np.iscomplexobj(h2_arr) and np.max(np.abs(h2_arr.imag)) > 1e-12:
            raise ValueError("h2_spatial must be real-valued.")
        h1_r = np.asarray(h1_arr.real, dtype=np.float64)
        h2_r = np.asarray(h2_arr.real, dtype=np.float64)
        if h1_r.ndim != 2 or h1_r.shape[0] != h1_r.shape[1]:
            raise ValueError(f"h1_spatial must be square 2D, got shape {h1_r.shape}")
        ncas = h1_r.shape[0]
        if h2_r.shape != (ncas, ncas, ncas, ncas):
            raise ValueError(f"h2_spatial must have shape {(ncas,)*4}, got {h2_r.shape}")
        if not np.allclose(h1_r, h1_r.T, atol=1e-8):
            raise ValueError("h1_spatial must be symmetric (Hermitian).")
        nso = 2 * ncas
        if not (0 <= nelec <= nso):
            raise ValueError(f"nelec must satisfy 0 <= nelec <= {nso}, got {nelec}")
        h1_so = np.zeros((nso, nso), dtype=np.float64)
        h2_so = np.zeros((nso, nso, nso, nso), dtype=np.float64)

        for p in range(ncas):
            for q in range(ncas):
                val = float(h1_r[p, q])
                if abs(val) > tol:
                    h1_so[2 * p, 2 * q] = val
                    h1_so[2 * p + 1, 2 * q + 1] = val

        nz2 = np.argwhere(np.abs(h2_r) > tol)
        for p, q, r, s in nz2:
            val = 0.5 * float(h2_r[p, q, r, s])
            for sig in (0, 1):
                for tau in (0, 1):
                    h2_so[2 * p + sig, 2 * r + tau, 2 * s + tau, 2 * q + sig] += val

        return cls.from_spin_orbital_integrals(
            h1_so, h2_so, ecore, nelec, e_hf_ref=e_hf_ref, e_casci_ref=e_casci_ref, name=name, tol=tol
        )

    @classmethod
    def from_spin_orbital_integrals(
        cls,
        h1_so: np.ndarray,
        h2_so: np.ndarray,
        ecore: float,
        nelec: int,
        e_hf_ref: Optional[float] = None,
        e_casci_ref: Optional[float] = None,
        name: str = "molecule",
        tol: float = 1e-12,
    ) -> "FermionHamiltonian":
        """Build exact Majorana Hamiltonian from spin-orbital tensors ``h1_so`` and ``h2_so``.

        Uses the pre-scaled physicist convention (no implicit ``1/2`` factor):
        ``H = ecore + sum_{p,q} h1_so[p,q] a^dagger_p a_q + sum_{p,q,r,s} h2_so[p,q,r,s] a^dagger_p a^dagger_q a_r a_s``.
        Note that Qiskit Nature users who store blocked ``(alpha..., beta...)`` spin ordering
        should interleave indices or supply consistent ``nelec`` occupation ordering.
        """
        h1_arr = np.asarray(h1_so)
        h2_arr = np.asarray(h2_so)
        if np.iscomplexobj(h1_arr) and np.max(np.abs(h1_arr.imag)) > 1e-12:
            raise ValueError("h1_so must be real-valued.")
        if np.iscomplexobj(h2_arr) and np.max(np.abs(h2_arr.imag)) > 1e-12:
            raise ValueError("h2_so must be real-valued.")
        h1_r = np.asarray(h1_arr.real, dtype=np.float64)
        h2_r = np.asarray(h2_arr.real, dtype=np.float64)
        if h1_r.ndim != 2 or h1_r.shape[0] != h1_r.shape[1]:
            raise ValueError(f"h1_so must be square 2D, got shape {h1_r.shape}")
        nso = h1_r.shape[0]
        if h2_r.shape != (nso, nso, nso, nso):
            raise ValueError(f"h2_so must have shape {(nso,)*4}, got {h2_r.shape}")
        if not np.allclose(h1_r, h1_r.T, atol=1e-8):
            raise ValueError("h1_so must be symmetric (Hermitian).")
        if not (0 <= nelec <= nso):
            raise ValueError(f"nelec must satisfy 0 <= nelec <= {nso}, got {nelec}")
        h1_so, h2_so = h1_r, h2_r
        terms: Dict[Tuple[int, ...], complex] = {(): complex(ecore)}

        def add_prod(idx_list, coeff):
            arr = list(idx_list)
            sign = 1.0
            for i in range(1, len(arr)):
                j = i
                while j > 0 and arr[j - 1] > arr[j]:
                    arr[j - 1], arr[j] = arr[j], arr[j - 1]
                    sign = -sign
                    j -= 1
            reduced = []
            k = 0
            while k < len(arr):
                if k + 1 < len(arr) and arr[k] == arr[k + 1]:
                    k += 2
                else:
                    reduced.append(arr[k])
                    k += 1
            key = tuple(reduced)
            terms[key] = terms.get(key, 0.0j) + sign * coeff

        for p in range(nso):
            for q in range(nso):
                c = float(h1_so[p, q])
                if abs(c) < tol:
                    continue
                for i1, s1 in ((2 * p, 0.5), (2 * p + 1, -0.5j)):
                    for i2, s2 in ((2 * q, 0.5), (2 * q + 1, 0.5j)):
                        add_prod((i1, i2), c * s1 * s2)

        nz = np.argwhere(np.abs(h2_so) > tol)
        for p, q, r, s in nz:
            if p == q or r == s:
                continue
            c = float(h2_so[p, q, r, s])
            for i1, s1 in ((2 * p, 0.5), (2 * p + 1, -0.5j)):
                for i2, s2 in ((2 * q, 0.5), (2 * q + 1, -0.5j)):
                    c12 = c * s1 * s2
                    for i3, s3 in ((2 * r, 0.5), (2 * r + 1, 0.5j)):
                        c123 = c12 * s3
                        for i4, s4 in ((2 * s, 0.5), (2 * s + 1, 0.5j)):
                            add_prod((i1, i2, i3, i4), c123 * s4)

        cleaned = {k: v for k, v in terms.items() if abs(v) > tol}
        return cls(
            n_qubits=nso,
            nelec=nelec,
            ecore=float(ecore),
            majorana_terms=cleaned,
            e_hf_ref=e_hf_ref,
            e_casci_ref=e_casci_ref,
            name=name,
        )


@dataclass
class FermionMapping:
    """Exact Majorana representation of a fermion-to-qubit mapping on ``n_qubits`` qubits.

    Validates Majorana Hermiticity and canonical anticommutation
    ``{gamma_j, gamma_k} = 2 delta_{jk} I`` on construction, which guarantees
    exact algebraic isospectrality of every mapped Hamiltonian.
    """
    name: str
    n_qubits: int
    gammas: List[Majorana]
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self):
        verify_majorana_algebra(self.gammas, self.n_qubits)

    def map_hamiltonian(self, fham: FermionHamiltonian) -> Dict[Tuple[int, int], float]:
        """Transform Majorana Hamiltonian into exact qubit Pauli dictionary ``{(x_mask, z_mask): real_coeff}``."""
        if fham.n_qubits != self.n_qubits:
            raise ValueError(f"Qubit mismatch: mapping has {self.n_qubits}, Hamiltonian has {fham.n_qubits}")
        qham: Dict[Tuple[int, int], complex] = {}
        gammas = self.gammas
        for idxs, coeff in fham.majorana_terms.items():
            x, z, p = 0, 0, 0
            for m in idxs:
                gx, gz, gp = gammas[m]
                swaps = (z & gx).bit_count()
                x ^= gx
                z ^= gz
                p = (p + gp + 2 * swaps) & 3
            p_h = (x & z).bit_count() & 3
            dp = (p - p_h) & 3
            phase = (1.0, 1.0j, -1.0, -1.0j)[dp]
            key = (x, z)
            qham[key] = qham.get(key, 0.0j) + coeff * phase

        out: Dict[Tuple[int, int], float] = {}
        for k, v in qham.items():
            if abs(v) > 1e-11:
                if abs(v.imag) > 1e-8:
                    raise ValueError(f"Non-Hermitian Pauli coefficient {v} for {k}")
                out[k] = float(v.real)
        return out

    def hf_energy_analytic(self, fham: FermionHamiltonian) -> float:
        """Compute exact ``<ref | H_mapped | ref>`` in ``O(M * n)`` time via stabilizer group membership.

        Evaluates the expectation value of the occupation-number basis determinant
        occupying spin-orbitals ``0 .. fham.nelec - 1`` without forming a ``2^n`` statevector.
        """
        n = self.n_qubits
        nelec = fham.nelec
        if not (0 <= nelec <= n):
            raise ValueError(f"nelec must satisfy 0 <= nelec <= {n}, got {nelec}")
        qham = self.map_hamiltonian(fham)

        stab_x = []
        stab_z = []
        stab_p = []
        for p in range(n):
            g0, g1 = self.gammas[2 * p], self.gammas[2 * p + 1]
            xm, zm, pm = pauli_mul(g0[0], g0[1], g0[2], g1[0], g1[1], g1[2])
            pm = (pm + 1) & 3
            if p >= nelec:
                pm = (pm + 2) & 3
            stab_x.append(xm)
            stab_z.append(zm)
            stab_p.append(pm)

        pivots = []
        for i in range(n):
            vx, vz, vp = stab_x[i], stab_z[i], stab_p[i]
            for col, bx, bz, bp in pivots:
                bit = ((vx >> col) & 1) if col < n else ((vz >> (col - n)) & 1)
                if bit:
                    vx, vz, vp = pauli_mul(vx, vz, vp, bx, bz, bp)
            if vx:
                col = (vx & -vx).bit_length() - 1
            elif vz:
                col = n + (vz & -vz).bit_length() - 1
            else:
                raise ValueError("Dependent reference stabilizers encountered in hf_energy_analytic.")
            pivots.append((col, vx, vz, vp))

        e_hf = 0.0
        for (px, pz), coeff in qham.items():
            if px == 0 and pz == 0:
                e_hf += coeff
                continue
            commutes = True
            for i in range(n):
                if (((px & stab_z[i]).bit_count() + (pz & stab_x[i]).bit_count()) & 1) != 0:
                    commutes = False
                    break
            if not commutes:
                continue
            rx, rz, rp = px, pz, hermitian_phase(px, pz)
            for col, bx, bz, bp in pivots:
                bit = ((rx >> col) & 1) if col < n else ((rz >> (col - n)) & 1)
                if bit:
                    rx, rz, rp = pauli_mul(rx, rz, rp, bx, bz, bp)
            if rx != 0 or rz != 0:
                raise ValueError("Commuting Pauli operator not in stabilizer span.")
            if rp == 0:
                eig = 1.0
            elif rp == 2:
                eig = -1.0
            else:
                raise ValueError(f"Non-real stabilizer eigenvalue phase rp={rp} for Hermitian Pauli {(px, pz)}.")
            e_hf += coeff * eig
        return float(e_hf)


# =============================================================================
# Standard Literature Encodings
# =============================================================================
def jordan_wigner(n: int) -> FermionMapping:
    """Return the canonical Jordan-Wigner fermion-to-qubit mapping on ``n`` qubits."""
    gammas = []
    for p in range(n):
        z_str = (1 << p) - 1
        x0, z0 = (1 << p), z_str
        x1, z1 = (1 << p), z_str | (1 << p)
        gammas.append((x0, z0, hermitian_phase(x0, z0)))
        gammas.append((x1, z1, hermitian_phase(x1, z1)))
    return FermionMapping("Jordan-Wigner", n, gammas)


def parity_mapping(n: int) -> FermionMapping:
    """Return the standard Parity fermion-to-qubit mapping on ``n`` qubits."""
    gammas = []
    for p in range(n):
        x_tail = ((1 << n) - 1) ^ ((1 << p) - 1)
        z_prev = (1 << (p - 1)) if p > 0 else 0
        x0, z0 = x_tail, z_prev
        x1, z1 = x_tail, (1 << p)
        gammas.append((x0, z0, hermitian_phase(x0, z0)))
        gammas.append((x1, z1, hermitian_phase(x1, z1)))
    return FermionMapping("Parity", n, gammas)


def bravyi_kitaev(n: int) -> FermionMapping:
    """Return the standard Bravyi-Kitaev Fenwick-tree mapping on ``n`` qubits.

    Uses canonical positive Hermitian phases (``hermitian_phase``) on each Majorana string;
    Hamiltonian spectra and Pauli weights are exact, though individual reference bitstring
    signs may differ by local Z flips from implementations using alternative sign conventions.
    """
    m = 1
    while m < n:
        m <<= 1
    beta = np.array([[1]], dtype=int)
    while beta.shape[0] < m:
        k = beta.shape[0]
        top = np.hstack([beta, np.zeros((k, k), dtype=int)])
        bot = np.hstack([np.zeros((k, k), dtype=int), beta])
        bot[-1, :k] = 1
        beta = np.vstack([top, bot])
    beta = beta[:n, :n]
    beta_inv = np.zeros_like(beta)
    for col in range(n):
        e = np.zeros(n, dtype=int)
        e[col] = 1
        x = np.zeros(n, dtype=int)
        for row in range(n):
            s = e[row]
            for j in range(row):
                s ^= (beta[row, j] & x[j])
            x[row] = s
        beta_inv[:, col] = x

    jw = jordan_wigner(n).gammas
    gammas = []
    for xj, zj, _ in jw:
        xb, zb = 0, 0
        for p in range(n):
            if (xj >> p) & 1:
                for i in range(n):
                    if beta[i, p]:
                        xb ^= (1 << i)
            if (zj >> p) & 1:
                for j in range(n):
                    if beta_inv[p, j]:
                        zb ^= (1 << j)
        gammas.append((xb, zb, hermitian_phase(xb, zb)))
    return FermionMapping("Bravyi-Kitaev", n, gammas)


def _ternary_tree_leaves(children_map: Dict[int, List[Optional[int]]], root: int = 0):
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


def _pair_leaves_by_sibling(leaves) -> List[Tuple[int, int, int]]:
    """Pair ternary-tree leaves sharing the same parent first, then minimize product Pauli weight."""
    by_parent: Dict[int, List[int]] = {}
    for idx, lf in enumerate(leaves):
        by_parent.setdefault(lf[3], []).append(idx)

    pairs: List[Tuple[int, int, int]] = []
    leftovers: List[int] = []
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
        x0, z0 = leaves[i0][0], leaves[i0][1]
        best, best_c = rem[1], 10**9
        for i1 in rem[1:]:
            xp, zp, _ = pauli_mul(x0, z0, 0, leaves[i1][0], leaves[i1][1], 0)
            c = pauli_weight(xp, zp) * 10 + leaves[i0][5] + leaves[i1][5]
            if c < best_c:
                best_c, best = c, i1
        pairs.append((i0, best, leaves[i0][5] + leaves[best][5]))
        used.add(i0)
        used.add(best)

    pairs.sort(key=lambda t: t[2])
    return pairs


def jkmn_ternary_tree(n: int, sibling_paired: bool = False) -> FermionMapping:
    """Return the balanced JKMN ternary-tree mapping (Jiang et al., Quantum 4, 276, 2020).

    Parameters
    ----------
    n : int
        Number of fermionic modes (qubits).
    sibling_paired : bool, default=False
        If ``False``, assigns Majorana pairs in ascending leaf-depth order (standard
        depth-ordered JKMN). If ``True``, pairs sibling leaves sharing the same parent
        node first to minimize occupation-operator Pauli weight and reference-state
        entanglement (analogous to sibling-paired Bonsai/HATT trees).
    """
    children = {i: [None, None, None] for i in range(n)}
    next_id, queue = 1, [0]
    while next_id < n:
        u = queue.pop(0)
        for b in range(3):
            if next_id < n:
                children[u][b] = next_id
                queue.append(next_id)
                next_id += 1
    leaves = _ternary_tree_leaves(children, 0)
    if not sibling_paired:
        leaves.sort(key=lambda t: (t[5], t[3], t[4]))
        gammas = [(x, z, p) for (x, z, p, _, _, _) in leaves[:2 * n]]
        return FermionMapping("JKMN-Balanced", n, gammas)

    pairs = _pair_leaves_by_sibling(leaves)
    gammas = []
    for la, lb, _ in pairs[:n]:
        gammas.append((leaves[la][0], leaves[la][1], leaves[la][2]))
        gammas.append((leaves[lb][0], leaves[lb][1], leaves[lb][2]))
    return FermionMapping("JKMN-Sibling", n, gammas)


def jw_fiedler(fham: FermionHamiltonian, pair_spin: bool = True) -> FermionMapping:
    """Return Jordan-Wigner mapping with deterministic spectral Fiedler orbital ordering.

    When ``pair_spin=True`` and ``fham.n_qubits`` is even, computes the Fiedler vector
    over the ``(n/2) x (n/2)`` spatial-orbital coupling graph keeping spin pairs
    ``(2s, 2s+1)`` adjacent. For odd ``n_qubits`` (e.g., spinless fermion chains) or
    ``pair_spin=False``, orders all ``n`` spin-orbital modes directly.
    Eigenvector sign and component ties are canonicalized for cross-platform determinism
    when the Fiedler eigenvalue is simple (non-degenerate); if the second Laplacian
    eigenvalue is itself degenerate, eigenvector basis choice within that eigenspace
    remains LAPACK-dependent.
    """
    n = fham.n_qubits
    if pair_spin and (n % 2 == 0):
        m_nodes = n // 2
        if m_nodes <= 1:
            return FermionMapping("JW-Fiedler", n, list(jordan_wigner(n).gammas))
        W = np.zeros((m_nodes, m_nodes), dtype=np.float64)
        for idxs, v in fham.majorana_terms.items():
            if not idxs:
                continue
            nodes = sorted(set((m // 2) // 2 for m in idxs))
            av = abs(v)
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    W[nodes[i], nodes[j]] += av
                    W[nodes[j], nodes[i]] += av
    else:
        m_nodes = n
        if m_nodes <= 1:
            return FermionMapping("JW-Fiedler", n, list(jordan_wigner(n).gammas))
        W = np.zeros((m_nodes, m_nodes), dtype=np.float64)
        for idxs, v in fham.majorana_terms.items():
            if not idxs:
                continue
            nodes = sorted(set(m // 2 for m in idxs))
            av = abs(v)
            for i in range(len(nodes)):
                for j in range(i + 1, len(nodes)):
                    W[nodes[i], nodes[j]] += av
                    W[nodes[j], nodes[i]] += av

    W = 0.5 * (W + W.T) + 1e-12
    np.fill_diagonal(W, 0.0)
    L = np.diag(np.sum(W, axis=1)) - W
    _, evecs = np.linalg.eigh(L)
    fiedler = np.array(evecs[:, 1], dtype=np.float64)
    # Canonicalize eigenvector sign (first component with |v_i| > 1e-10 forced positive)
    for val in fiedler:
        if abs(val) > 1e-10:
            if val < 0.0:
                fiedler = -fiedler
            break
    # Deterministic tie-breaking on degenerate orbitals (e.g., pi orbitals of N2/CO2)
    node_order = sorted(range(m_nodes), key=lambda i: (round(float(fiedler[i]), 10), i))

    if pair_spin and (n % 2 == 0):
        perm = []
        for s in node_order:
            perm.extend([2 * s, 2 * s + 1])
    else:
        perm = node_order

    jw = jordan_wigner(n)
    gammas: List[Optional[Majorana]] = [None] * (2 * n)
    for pos, old_p in enumerate(perm):
        gammas[2 * old_p] = jw.gammas[2 * pos]
        gammas[2 * old_p + 1] = jw.gammas[2 * pos + 1]
    return FermionMapping("JW-Fiedler", n, gammas)  # type: ignore


def asymmetric_ternary_tree(
    fham: FermionHamiltonian,
    alpha_avg: float = 0.35,
    n_random_trees: int = 16,
    seed: int = 42,
) -> FermionMapping:
    """Build a standalone Stage-1 Hamiltonian-Adaptive Asymmetric Ternary Tree (sibling-paired).

    Note: Standalone ternary trees do not generally guarantee computational-basis
    (0-CZ) reference states. For guaranteed 0-CZ reference preparation, use
    ``HAATTCSMapper(preserve_comp_hf=True)``.
    """
    mapper = HAATTCSMapper(
        alpha_avg=alpha_avg,
        use_clifford=False,
        preserve_comp_hf=False,
        n_random_trees=n_random_trees,
        seed=seed,
    )
    return mapper.optimize(fham)


# =============================================================================
# HA-ATT-CS: Vectorized Clifford-Symplectic & Asymmetric Ternary-Tree Optimizer
# =============================================================================
class HAATTCSMapper:
    """
    Energy-Weighted Clifford-Symplectic & Asymmetric Ternary-Tree Fermion-to-Qubit Optimizer.

    In default mode (``preserve_comp_hf=True``), ``optimize()`` seeds from
    computational-basis encodings ``{JW-Fiedler, Jordan-Wigner, Bravyi-Kitaev}``
    and performs vectorized steepest-descent conjugation over the **complete
    5-class Hadamard-free (monomial) two-qubit Clifford move set**:
    ``CNOT(a,b)``, ``CZ(a,b)``, and ``S(target)-CNOT(a,b)``. This guarantees
    strictly 0-CZ computational-basis reference-state preparation.

    Optional Stage-1 Hamiltonian-adaptive asymmetric ternary trees and the full
    **9-class unrestricted two-qubit Clifford move set** are disabled by default
    and enabled when ``preserve_comp_hf=False``.

    Parameters
    ----------
    alpha_avg : float, default=0.35
        Weight of unweighted average Pauli weight relative to L1-weighted Pauli weight
        in the composite objective ``score = w_L1 + alpha_avg * w_avg``.
    use_clifford : bool, default=True
        Enable Stage-2 vectorized two-qubit Clifford steepest descent.
        Setting ``use_clifford=False`` requires ``preserve_comp_hf=False`` and returns
        a standalone Stage-1 asymmetric ternary tree.
    max_clifford_moves : int, default=64
        Maximum number of steepest-descent two-qubit Clifford moves applied per seed
        (each step evaluates all candidate moves in ``O(n^2 * M)`` vectorized bitwise time
        and applies the single steepest move until convergence or this cap).
    max_clifford_passes : int, optional
        Deprecated alias for ``max_clifford_moves``. If provided, overrides ``max_clifford_moves``.
    n_random_trees : int, default=16
        Number of biased asymmetric random ternary trees evaluated in Stage 1
        (used only when ``preserve_comp_hf=False``).
    local_clifford_span : int, optional
        If set (e.g., ``2``), restricts Clifford moves to qubit pairs ``|a - b| <= span``
        to preserve 1D hardware locality on heavy-hex topologies, and seeds strictly from
        1D encodings ``{JW-Fiedler, Jordan-Wigner}`` (omitting non-local BK and trees).
    preserve_comp_hf : bool, default=True
        Enforce Remark 1 (Computational-Basis Reference Preservation): seeds from
        computational-basis encodings and restricts Stage-2 moves to the complete
        5-class Hadamard-free Clifford subgroup ``{CNOT, CZ, S(target)-CNOT}``.
        Set ``False`` to enable Stage-1 asymmetric ternary trees plus all 9 unrestricted
        two-qubit Clifford weight classes.
    allow_s_cnot : bool, default=True
        Include the ``S(target)-CNOT`` weight classes ``(Z, Y)`` and ``(Y, Z)``.
        Set ``False`` only for controlled move-set ablation studies.
    n_rsd_restarts : int, default=5
        Number of deterministic fixed-seed randomized subsystem descent (RSD) restarts
        run in addition to deterministic steepest descent within the same move subgroup
        (automatically disabled when ``local_clifford_span`` is set unless explicitly
        requested). Set ``0`` for single-pass steepest descent only.
    seed : int, default=42
        Base RNG seed for deterministic RSD restarts (seeds ``seed .. seed + n_rsd_restarts - 1``)
        and optional Stage-1 random ternary trees.
    """

    def __init__(
        self,
        alpha_avg: float = 0.35,
        use_clifford: bool = True,
        max_clifford_moves: int = 64,
        max_clifford_passes: Optional[int] = None,
        n_random_trees: int = 16,
        local_clifford_span: Optional[int] = None,
        preserve_comp_hf: bool = True,
        allow_s_cnot: bool = True,
        n_rsd_restarts: int = 5,
        seed: int = 42,
    ):
        if alpha_avg < 0 or not np.isfinite(alpha_avg):
            raise ValueError(f"alpha_avg must be finite and >= 0, got {alpha_avg}")
        if max_clifford_passes is not None:
            warnings.warn(
                "max_clifford_passes is deprecated; use max_clifford_moves instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        moves_val = max_clifford_passes if max_clifford_passes is not None else max_clifford_moves
        if moves_val < 0:
            raise ValueError(f"max_clifford_moves must be >= 0, got {moves_val}")
        if local_clifford_span is not None and local_clifford_span < 1:
            raise ValueError(f"local_clifford_span must be >= 1 or None, got {local_clifford_span}")
        if n_rsd_restarts < 0:
            raise ValueError(f"n_rsd_restarts must be >= 0, got {n_rsd_restarts}")
        self.alpha_avg = float(alpha_avg)
        self.use_clifford = use_clifford
        self.max_clifford_moves = int(moves_val)
        self.max_clifford_passes = self.max_clifford_moves  # backward-compatible attribute alias
        self.n_random_trees = n_random_trees
        self.local_clifford_span = local_clifford_span
        self.preserve_comp_hf = preserve_comp_hf
        self.allow_s_cnot = allow_s_cnot
        self.n_rsd_restarts = int(n_rsd_restarts)
        self.seed = seed

    @staticmethod
    def _orbital_profile(fham: FermionHamiltonian):
        n = fham.n_qubits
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
        return node_load, pair_load

    @staticmethod
    def _skewed_tree(n: int, alpha_skew: float):
        children = {i: [None, None, None] for i in range(n)}
        open_slots = [(1, 0, 0), (1, 0, 1), (1, 0, 2)]
        for new_node in range(1, n):
            def key(s):
                d, u, b = s
                used = sum(1 for c in children[u] if c is not None)
                return (d + 0.65 * used * alpha_skew, used, u, b)

            open_slots.sort(key=key)
            d, u, b = open_slots.pop(0)
            children[u][b] = new_node
            for nb in range(3):
                open_slots.append((d + 1, new_node, nb))
        return children

    @staticmethod
    def _assign_sibling_paired(leaves, n: int, node_load: np.ndarray, pair_load: np.ndarray) -> List[Majorana]:
        pairs = _pair_leaves_by_sibling(leaves)
        orb_order = sorted(range(n), key=lambda p: (-float(node_load[p]), p))
        assigned = {}
        avail = list(range(n))

        def pdist(sa, sb):
            la, lb = pairs[sa][0], pairs[sb][0]
            xp, zp, _ = pauli_mul(leaves[la][0], leaves[la][1], 0, leaves[lb][0], leaves[lb][1], 0)
            return pauli_weight(xp, zp)

        for step, p in enumerate(orb_order):
            if step == 0:
                assigned[p] = avail.pop(0)
            else:
                best_s, best_sc = avail[0], float("inf")
                for s in avail:
                    sc = node_load[p] * pairs[s][2] * 0.5
                    for q, sq in assigned.items():
                        if pair_load[p, q] > 0:
                            sc += pair_load[p, q] * pdist(s, sq)
                    if sc < best_sc:
                        best_sc, best_s = sc, s
                avail.remove(best_s)
                assigned[p] = best_s

        gammas: List[Optional[Majorana]] = [None] * (2 * n)
        for p, s in assigned.items():
            la, lb, _ = pairs[s]
            gammas[2 * p] = (leaves[la][0], leaves[la][1], leaves[la][2])
            gammas[2 * p + 1] = (leaves[lb][0], leaves[lb][1], leaves[lb][2])
        return gammas  # type: ignore

    def _to_arrays(self, fham: FermionHamiltonian, gammas: List[Majorana]):
        """Map Hamiltonian once into vectorized ``uint64`` arrays ``(X, Z, W, absC)``."""
        if fham.n_qubits > 63:
            raise ValueError(f"Vectorized uint64 path supports up to 63 qubits, got {fham.n_qubits}")
        mp = FermionMapping("tmp", fham.n_qubits, gammas)
        qham = mp.map_hamiltonian(fham)
        items = [(x, z, abs(v)) for (x, z), v in qham.items() if not (x == 0 and z == 0)]
        X = np.array([it[0] for it in items], dtype=np.uint64)
        Z = np.array([it[1] for it in items], dtype=np.uint64)
        C = np.array([it[2] for it in items], dtype=np.float64)
        W = np.array([pauli_weight(it[0], it[1]) for it in items], dtype=np.int32)
        return X, Z, W, C

    def _score_arrays(self, W: np.ndarray, C: np.ndarray) -> float:
        l1 = float(np.sum(C))
        l1_wt = float(np.dot(W, C) / l1) if l1 > 0 else 0.0
        avg_wt = float(np.mean(W)) if len(W) else 0.0
        return l1_wt + self.alpha_avg * avg_wt

    def _clifford_steepest_descent(self, fham: FermionHamiltonian, start_gammas: List[Majorana]):
        """
        Vectorized two-qubit Clifford steepest descent over ``uint64`` Pauli arrays.

        Each move evaluation touches only qubits ``a`` and ``b`` in ``O(M)`` bitwise ops,
        giving ``O(n^2 * M)`` per greedy move selection.

        Two-qubit entangling Cliffords partition into exactly 9 Pauli-weight equivalence
        classes indexed by the single-qubit Pauli pair ``(P_a, P_b) in {X, Y, Z}^2``
        whose weight-1 support is preserved by the move (each move maps single-qubit
        ``P_a`` on ``a`` and ``P_b`` on ``b`` to weight-1 Paulis, while leaving the
        remaining weight-1 Paulis stretched to weight 2):
        - **Complete 5-class Hadamard-free set** (``preserve_comp_hf=True``):
            1. ``(Z, Z)``: ``CZ(a, b)`` (``a < b``)
            2. ``(Z, X)`` / ``(X, Z)``: ``CNOT(a, b)`` (all ``a != b``)
            3. ``(Z, Y)`` / ``(Y, Z)``: ``S_CNOT(a, b)`` = ``S(b)`` then ``CNOT(a, b)`` (all ``a != b``)
        - **4 remaining unrestricted classes** (added when ``preserve_comp_hf=False``):
            4. ``(X, X)``: ``H_CNOT(a, b)`` = ``H(a)`` then ``CNOT(a, b)`` (``a < b``)
            5. ``(X, Y)`` / ``(Y, X)``: ``HS_CNOT(a, b)`` = ``H(a), S(b)`` then ``CNOT(a, b)`` (all ``a != b``)
            6. ``(Y, Y)``: ``SHS_CNOT(a, b)`` = ``S(a), H(a), S(b)`` then ``CNOT(a, b)`` (``a < b``)
        """
        n = fham.n_qubits
        if n > 63:
            raise ValueError(f"Vectorized uint64 path supports up to 63 qubits, got {n}")
        gammas = list(start_gammas)
        X, Z, W, C = self._to_arrays(fham, gammas)
        if len(C) == 0:
            return gammas, 0.0, [], True, 0
        inv_l1 = 1.0 / float(np.sum(C))
        inv_m = self.alpha_avg / float(len(C))
        coeff_w = C * inv_l1 + inv_m
        cur_score = float(np.dot(W, coeff_w))

        moves_applied = []
        converged = False
        candidate_evals = 0

        for _ in range(self.max_clifford_moves):
            xb = [(X >> np.uint64(q)) & np.uint64(1) for q in range(n)]
            zb = [(Z >> np.uint64(q)) & np.uint64(1) for q in range(n)]
            act = [xb[q] | zb[q] for q in range(n)]

            best_delta = -1e-7
            best_move = None

            for a in range(n):
                xa, za, aa = xb[a], zb[a], act[a]
                za_s = za ^ xa  # Z bit on a after S(a)
                for b in range(n):
                    if a == b:
                        continue
                    if self.local_clifford_span is not None and abs(a - b) > self.local_clifford_span:
                        continue
                    x_b, z_b, ab = xb[b], zb[b], act[b]
                    old_ab = (aa + ab).astype(np.int8)
                    zb_s = z_b ^ x_b  # Z bit on b after S(b)

                    # Class (Z, X) & (X, Z): CNOT(a, b)
                    nza1 = za ^ z_b
                    nxb1 = x_b ^ xa
                    d1 = float(np.dot((((xa | nza1) + (nxb1 | z_b)).astype(np.int8) - old_ab), coeff_w))
                    candidate_evals += 1
                    if d1 < best_delta:
                        best_delta, best_move = d1, ("CNOT", a, b)

                    # Class (Z, Z): CZ(a, b) (symmetric -> evaluate once for a < b)
                    if a < b:
                        nza2 = za ^ x_b
                        nzb2 = z_b ^ xa
                        d2 = float(np.dot((((xa | nza2) + (x_b | nzb2)).astype(np.int8) - old_ab), coeff_w))
                        candidate_evals += 1
                        if d2 < best_delta:
                            best_delta, best_move = d2, ("CZ", a, b)

                    # Class (Z, Y) & (Y, Z): S(b) on target b, then CNOT(a, b) (in G_comp)
                    if self.allow_s_cnot:
                        nza3 = za ^ zb_s
                        d3 = float(np.dot((((xa | nza3) + (nxb1 | zb_s)).astype(np.int8) - old_ab), coeff_w))
                        candidate_evals += 1
                        if d3 < best_delta:
                            best_delta, best_move = d3, ("S_CNOT", a, b)

                    if not self.preserve_comp_hf:
                        # Class (X, X): H(a) then CNOT(a, b) (symmetric -> a < b only)
                        if a < b:
                            nza4 = xa ^ z_b
                            nxb4 = x_b ^ za
                            d4 = float(np.dot((((za | nza4) + (nxb4 | z_b)).astype(np.int8) - old_ab), coeff_w))
                            candidate_evals += 1
                            if d4 < best_delta:
                                best_delta, best_move = d4, ("H_CNOT", a, b)

                        # Class (X, Y) & (Y, X): H(a), S(b) then CNOT(a, b) (all a != b)
                        # After H(a): (x_a', z_a') = (z_a, x_a); after S(b): z_b' = z_b ^ x_b
                        # After CNOT(a, b): z_a'' = x_a ^ zb_s, x_b'' = x_b ^ z_a
                        nza5 = xa ^ zb_s
                        nxb5 = x_b ^ za
                        d5 = float(np.dot((((za | nza5) + (nxb5 | zb_s)).astype(np.int8) - old_ab), coeff_w))
                        candidate_evals += 1
                        if d5 < best_delta:
                            best_delta, best_move = d5, ("HS_CNOT", a, b)

                        # Class (Y, Y): S(a), H(a), S(b) then CNOT(a, b) (symmetric -> a < b only)
                        # After S(a): z_a' = za_s; after H(a): (x_a'', z_a'') = (za_s, x_a)
                        # After S(b): z_b' = zb_s; after CNOT(a, b): z_a''' = x_a ^ zb_s, x_b'' = x_b ^ za_s
                        if a < b:
                            nza6 = xa ^ zb_s
                            nxb6 = x_b ^ za_s
                            d6 = float(np.dot((((za_s | nza6) + (nxb6 | zb_s)).astype(np.int8) - old_ab), coeff_w))
                            candidate_evals += 1
                            if d6 < best_delta:
                                best_delta, best_move = d6, ("SHS_CNOT", a, b)

            if best_move is None:
                converged = True
                break

            kind, a, b = best_move
            moves_applied.append(best_move)
            am, bm = np.uint64(1 << a), np.uint64(1 << b)

            if kind == "CNOT":
                gammas = apply_cnot(gammas, a, b)
                xa_m = (X & am) != 0
                zb_m = (Z & bm) != 0
                X ^= np.where(xa_m, bm, np.uint64(0))
                Z ^= np.where(zb_m, am, np.uint64(0))
            elif kind == "CZ":
                gammas = apply_cz(gammas, a, b)
                xa_m = (X & am) != 0
                xb_m = (X & bm) != 0
                Z ^= np.where(xa_m, bm, np.uint64(0)) ^ np.where(xb_m, am, np.uint64(0))
            elif kind == "S_CNOT":
                gammas = apply_cnot(apply_s_gate(gammas, b), a, b)
                Z ^= np.where((X & bm) != 0, bm, np.uint64(0))
                xa_m = (X & am) != 0
                zb_m = (Z & bm) != 0
                X ^= np.where(xa_m, bm, np.uint64(0))
                Z ^= np.where(zb_m, am, np.uint64(0))
            elif kind == "H_CNOT":
                gammas = apply_cnot(apply_hadamard(gammas, a), a, b)
                xa_m = (X & am) != 0
                za_m = (Z & am) != 0
                X = (X & ~am) | np.where(za_m, am, np.uint64(0))
                Z = (Z & ~am) | np.where(xa_m, am, np.uint64(0))
                xa2_m = (X & am) != 0
                zb_m = (Z & bm) != 0
                X ^= np.where(xa2_m, bm, np.uint64(0))
                Z ^= np.where(zb_m, am, np.uint64(0))
            elif kind == "HS_CNOT":
                gammas = apply_cnot(apply_s_gate(apply_hadamard(gammas, a), b), a, b)
                xa_m = (X & am) != 0
                za_m = (Z & am) != 0
                X = (X & ~am) | np.where(za_m, am, np.uint64(0))
                Z = (Z & ~am) | np.where(xa_m, am, np.uint64(0))
                Z ^= np.where((X & bm) != 0, bm, np.uint64(0))
                xa2_m = (X & am) != 0
                zb2_m = (Z & bm) != 0
                X ^= np.where(xa2_m, bm, np.uint64(0))
                Z ^= np.where(zb2_m, am, np.uint64(0))
            elif kind == "SHS_CNOT":
                gammas = apply_cnot(apply_s_gate(apply_hadamard(apply_s_gate(gammas, a), a), b), a, b)
                Z ^= np.where((X & am) != 0, am, np.uint64(0))
                xa_m = (X & am) != 0
                za_m = (Z & am) != 0
                X = (X & ~am) | np.where(za_m, am, np.uint64(0))
                Z = (Z & ~am) | np.where(xa_m, am, np.uint64(0))
                Z ^= np.where((X & bm) != 0, bm, np.uint64(0))
                xa2_m = (X & am) != 0
                zb2_m = (Z & bm) != 0
                X ^= np.where(xa2_m, bm, np.uint64(0))
                Z ^= np.where(zb2_m, am, np.uint64(0))

            cur_score += best_delta

        return gammas, cur_score, moves_applied, converged, candidate_evals

    def _build_stage1_tree(self, fham: FermionHamiltonian) -> Tuple[List[Majorana], str]:
        """Construct and select the best Stage-1 asymmetric sibling-paired ternary tree."""
        n = fham.n_qubits
        rng = random.Random(self.seed)
        node_load, pair_load = self._orbital_profile(fham)

        best_tree_g: Optional[List[Majorana]] = None
        best_tree_sc = float("inf")
        best_tree_tag = ""

        trees = [(f"skew_{sk}", self._skewed_tree(n, sk)) for sk in (0.0, 0.35, 0.7, 1.1, 1.8)]
        for r_i in range(self.n_random_trees):
            children = {i: [None, None, None] for i in range(n)}
            open_slots = [(1, 0, 0), (1, 0, 1), (1, 0, 2)]
            bias = rng.uniform(0.15, 2.0)
            for new_node in range(1, n):
                ws = [math.exp(-bias * (s[0] + 0.5 * sum(1 for c in children[s[1]] if c is not None))) for s in open_slots]
                idx = rng.choices(range(len(open_slots)), weights=ws, k=1)[0]
                d, u, b = open_slots.pop(idx)
                children[u][b] = new_node
                for nb in range(3):
                    open_slots.append((d + 1, new_node, nb))
            trees.append((f"rand_{r_i}", children))

        for ttag, tree in trees:
            leaves = _ternary_tree_leaves(tree, 0)
            g = self._assign_sibling_paired(leaves, n, node_load, pair_load)
            _, _, W, C = self._to_arrays(fham, g)
            sc = self._score_arrays(W, C)
            if sc < best_tree_sc:
                best_tree_sc, best_tree_g, best_tree_tag = sc, g, ttag

        return best_tree_g, best_tree_tag  # type: ignore

    def _rsd_descent(
        self,
        fham: FermionHamiltonian,
        start_gammas: List[Majorana],
        rng_seed: int,
        n_probes: Optional[int] = None,
        polish: bool = True,
    ):
        """Fast 2-qubit randomized pair descent (Yang et al. 2026 style) + optional greedy polish.

        Each probe samples a random unordered pair ``(a, b)``, evaluates all allowed moves
        in the active Clifford subgroup (5 Hadamard-free classes by default, or all 9 if
        ``preserve_comp_hf=False``) in O(M) bitwise time, and immediately applies the best
        strictly improving move (delta < -1e-7). When ``polish=True``, follows up with a
        full-system deterministic steepest-descent pass to exact local convergence.
        """
        n = fham.n_qubits
        rng = random.Random(rng_seed)
        gammas = list(start_gammas)
        X, Z, W, C = self._to_arrays(fham, gammas)
        if len(C) == 0:
            return gammas, 0.0, [], True, 0
        inv_l1 = 1.0 / float(np.sum(C))
        inv_m = self.alpha_avg / float(len(C))
        coeff_w = C * inv_l1 + inv_m
        cur_score = float(np.dot(W, coeff_w))

        probes = n_probes if n_probes is not None else max(300, 12 * n * n)
        moves_applied = []
        evals = 0
        stall_probes = 0
        max_stall = max(200, 4 * n * n)

        for _ in range(probes):
            if stall_probes >= max_stall:
                break
            a = rng.randrange(n)
            b = rng.randrange(n - 1)
            if b >= a:
                b += 1
            if a > b:
                a, b = b, a
            if self.local_clifford_span is not None and (b - a) > self.local_clifford_span:
                continue

            xa = (X >> np.uint64(a)) & np.uint64(1)
            za = (Z >> np.uint64(a)) & np.uint64(1)
            x_b = (X >> np.uint64(b)) & np.uint64(1)
            z_b = (Z >> np.uint64(b)) & np.uint64(1)
            old_ab = ((xa | za) + (x_b | z_b)).astype(np.int8)
            za_s = za ^ xa
            zb_s = z_b ^ x_b

            best_delta = -1e-7
            best_move = None

            # CNOT(a, b) and CNOT(b, a)
            d = float(np.dot((((xa | (za ^ z_b)) + ((x_b ^ xa) | z_b)).astype(np.int8) - old_ab), coeff_w))
            evals += 1
            if d < best_delta:
                best_delta, best_move = d, ("CNOT", a, b)

            d = float(np.dot(((((xa ^ x_b) | za) + (x_b | (z_b ^ za))).astype(np.int8) - old_ab), coeff_w))
            evals += 1
            if d < best_delta:
                best_delta, best_move = d, ("CNOT", b, a)

            # CZ(a, b)
            d = float(np.dot((((xa | (za ^ x_b)) + (x_b | (z_b ^ xa))).astype(np.int8) - old_ab), coeff_w))
            evals += 1
            if d < best_delta:
                best_delta, best_move = d, ("CZ", a, b)

            # S_CNOT(a, b) and S_CNOT(b, a)
            if self.allow_s_cnot:
                d = float(np.dot((((xa | (za ^ zb_s)) + ((x_b ^ xa) | zb_s)).astype(np.int8) - old_ab), coeff_w))
                evals += 1
                if d < best_delta:
                    best_delta, best_move = d, ("S_CNOT", a, b)

                d = float(np.dot(((((xa ^ x_b) | za_s) + (x_b | (z_b ^ za_s))).astype(np.int8) - old_ab), coeff_w))
                evals += 1
                if d < best_delta:
                    best_delta, best_move = d, ("S_CNOT", b, a)

            if not self.preserve_comp_hf:
                d = float(np.dot((((za | (xa ^ z_b)) + ((x_b ^ za) | z_b)).astype(np.int8) - old_ab), coeff_w))
                evals += 1
                if d < best_delta:
                    best_delta, best_move = d, ("H_CNOT", a, b)

                d = float(np.dot((((za | (xa ^ zb_s)) + ((x_b ^ za) | zb_s)).astype(np.int8) - old_ab), coeff_w))
                evals += 1
                if d < best_delta:
                    best_delta, best_move = d, ("HS_CNOT", a, b)

                d = float(np.dot((((z_b | (x_b ^ za_s)) + ((xa ^ z_b) | za_s)).astype(np.int8) - old_ab), coeff_w))
                evals += 1
                if d < best_delta:
                    best_delta, best_move = d, ("HS_CNOT", b, a)

                d = float(np.dot((((za_s | (xa ^ zb_s)) + ((x_b ^ za_s) | zb_s)).astype(np.int8) - old_ab), coeff_w))
                evals += 1
                if d < best_delta:
                    best_delta, best_move = d, ("SHS_CNOT", a, b)

            if best_move is None:
                stall_probes += 1
                continue

            stall_probes = 0
            kind, u, v = best_move
            moves_applied.append(best_move)
            um, vm = np.uint64(1 << u), np.uint64(1 << v)
            if kind == "CNOT":
                gammas = apply_cnot(gammas, u, v)
                xu_m, zv_m = (X & um) != 0, (Z & vm) != 0
                X ^= np.where(xu_m, vm, np.uint64(0))
                Z ^= np.where(zv_m, um, np.uint64(0))
            elif kind == "CZ":
                gammas = apply_cz(gammas, u, v)
                xu_m, xv_m = (X & um) != 0, (X & vm) != 0
                Z ^= np.where(xu_m, vm, np.uint64(0)) ^ np.where(xv_m, um, np.uint64(0))
            elif kind == "S_CNOT":
                gammas = apply_cnot(apply_s_gate(gammas, v), u, v)
                Z ^= np.where((X & vm) != 0, vm, np.uint64(0))
                xu_m, zv_m = (X & um) != 0, (Z & vm) != 0
                X ^= np.where(xu_m, vm, np.uint64(0))
                Z ^= np.where(zv_m, um, np.uint64(0))
            elif kind == "H_CNOT":
                gammas = apply_cnot(apply_hadamard(gammas, u), u, v)
                xu_m, zu_m = (X & um) != 0, (Z & um) != 0
                X = (X & ~um) | np.where(zu_m, um, np.uint64(0))
                Z = (Z & ~um) | np.where(xu_m, um, np.uint64(0))
                xu2_m, zv_m = (X & um) != 0, (Z & vm) != 0
                X ^= np.where(xu2_m, vm, np.uint64(0))
                Z ^= np.where(zv_m, um, np.uint64(0))
            elif kind == "HS_CNOT":
                gammas = apply_cnot(apply_s_gate(apply_hadamard(gammas, u), v), u, v)
                xu_m, zu_m = (X & um) != 0, (Z & um) != 0
                X = (X & ~um) | np.where(zu_m, um, np.uint64(0))
                Z = (Z & ~um) | np.where(xu_m, um, np.uint64(0))
                Z ^= np.where((X & vm) != 0, vm, np.uint64(0))
                xu2_m, zv2_m = (X & um) != 0, (Z & vm) != 0
                X ^= np.where(xu2_m, vm, np.uint64(0))
                Z ^= np.where(zv2_m, um, np.uint64(0))
            elif kind == "SHS_CNOT":
                gammas = apply_cnot(apply_s_gate(apply_hadamard(apply_s_gate(gammas, u), u), v), u, v)
                Z ^= np.where((X & um) != 0, um, np.uint64(0))
                xu_m, zu_m = (X & um) != 0, (Z & um) != 0
                X = (X & ~um) | np.where(zu_m, um, np.uint64(0))
                Z = (Z & ~um) | np.where(xu_m, um, np.uint64(0))
                Z ^= np.where((X & vm) != 0, vm, np.uint64(0))
                xu2_m, zv2_m = (X & um) != 0, (Z & vm) != 0
                X ^= np.where(xu2_m, vm, np.uint64(0))
                Z ^= np.where(zv2_m, um, np.uint64(0))
            cur_score += best_delta

        if not polish:
            return gammas, cur_score, moves_applied, (stall_probes >= max_stall), evals

        # Final deterministic steepest-descent polish to exact local minimum
        pol_g, pol_sc, pol_moves, pol_conv, pol_evals = self._clifford_steepest_descent(fham, gammas)
        return pol_g, pol_sc, moves_applied + pol_moves, pol_conv, evals + pol_evals

    def optimize(self, fham: FermionHamiltonian) -> FermionMapping:
        """Optimize a fermion-to-qubit mapping tailored to ``fham`` and return a verified ``FermionMapping``.

        Default mode (``preserve_comp_hf=True, n_rsd_restarts=5``) runs deterministic steepest
        descent from all three computational-basis seeds ``{JW-Fiedler, JW, BK}`` plus 5
        fixed-seed 2-qubit randomized pair descent (RSD) restarts with full-system polish
        within the same complete 5-class Hadamard-free subgroup (guaranteed 0 HF-CZ).
        """
        n = fham.n_qubits
        if n > 63:
            raise ValueError(f"HFCSMapper supports up to 63 qubits, got {n}")

        if not self.use_clifford:
            if self.preserve_comp_hf:
                raise ValueError(
                    "preserve_comp_hf=True cannot be combined with use_clifford=False because "
                    "standalone ternary trees do not guarantee computational-basis HF states. "
                    "Pass preserve_comp_hf=False or call asymmetric_ternary_tree(fham)."
                )
            best_tree_g, best_tree_tag = self._build_stage1_tree(fham)
            return FermionMapping("HA-ATT-Tree", n, best_tree_g, metadata={"tree": best_tree_tag})

        if self.local_clifford_span is not None:
            starts = [
                ("JW-Fiedler", jw_fiedler(fham).gammas),
                ("Jordan-Wigner", jordan_wigner(n).gammas),
            ]
        elif self.preserve_comp_hf:
            starts = [
                ("JW-Fiedler", jw_fiedler(fham).gammas),
                ("Jordan-Wigner", jordan_wigner(n).gammas),
                ("Bravyi-Kitaev", bravyi_kitaev(n).gammas),
            ]
        else:
            best_tree_g, best_tree_tag = self._build_stage1_tree(fham)
            starts = [
                (f"HA-ATT({best_tree_tag})", best_tree_g),
                ("JW-Fiedler", jw_fiedler(fham).gammas),
                ("Jordan-Wigner", jordan_wigner(n).gammas),
                ("Bravyi-Kitaev", bravyi_kitaev(n).gammas),
                ("JKMN-Sibling", jkmn_ternary_tree(n, sibling_paired=True).gammas),
            ]

        best_g, best_sc, best_meta = None, float("inf"), {}
        total_evals = 0
        all_converged = True
        pass_move_counts: List[int] = []

        def _consider(sname: str, opt_g, opt_sc: float, moves, conv: bool, evals: int, strategy: str):
            nonlocal best_g, best_sc, best_meta, total_evals, all_converged
            total_evals += evals
            all_converged = all_converged and bool(conv)
            pass_move_counts.append(len(moves))
            if opt_sc < best_sc - 1e-12:
                best_sc = opt_sc
                best_g = opt_g
                move_counts: Dict[str, int] = {}
                for mv in moves:
                    move_counts[mv[0]] = move_counts.get(mv[0], 0) + 1
                best_meta = {
                    "seed_mapping": sname,
                    "strategy": strategy,
                    "clifford_moves": len(moves),
                    "move_breakdown": move_counts,
                    "converged": conv,
                    "preserve_comp_hf": self.preserve_comp_hf,
                    "objective_score": float(opt_sc),
                }

        # Pass 1: Deterministic steepest descent from every seed
        for sname, sg in starts:
            opt_g, opt_sc, moves, conv, evals = self._clifford_steepest_descent(fham, sg)
            _consider(sname, opt_g, opt_sc, moves, conv, evals, "greedy")

        # Pass 2: Multi-restart 2-qubit RSD + polish inside the same move subgroup
        n_restarts = 0 if self.local_clifford_span is not None else self.n_rsd_restarts
        if n_restarts > 0 and n >= 4:
            for r_i in range(n_restarts):
                sname, sg = starts[r_i % len(starts)]
                opt_g, opt_sc, moves, conv, evals = self._rsd_descent(fham, sg, self.seed + r_i, polish=True)
                _consider(f"{sname}+RSD({self.seed + r_i})", opt_g, opt_sc, moves, conv, evals, "rsd_polish")

        best_meta["total_candidate_evals"] = int(total_evals)
        best_meta["n_rsd_restarts"] = int(n_restarts)
        best_meta["all_passes_converged"] = bool(all_converged)
        best_meta["pass_move_counts"] = pass_move_counts
        mapping = FermionMapping("HFCS", n, best_g, metadata=best_meta)
        e_ref_opt = mapping.hf_energy_analytic(fham)
        e_ref_jw = jordan_wigner(n).hf_energy_analytic(fham)
        ref_err = abs(e_ref_opt - e_ref_jw)
        if ref_err >= 1e-10:
            raise RuntimeError(f"HFCS reference energy mismatch: |{e_ref_opt - e_ref_jw:.3e}| >= 1e-10 Ha")
        best_meta["ref_energy_err_ha"] = float(ref_err)
        return mapping


# Primary clean class alias (Hadamard-Free Clifford-Symplectic)
HFCSMapper = HAATTCSMapper


def hatt_official(fham: FermionHamiltonian, weighted: bool = False) -> FermionMapping:
    """Exact implementation of upstream HATT (Liu et al., HPCA 2025; ``acasta-yhliu/hattmapper``).

    Matches ``hatt_mapper.py`` (commit ``ecba157``) in node pairing, vacuum Z-preservation,
    bottom-up ternary tree construction, and unweighted Pauli-weight argmin selection
    (verified against committed golden fixtures to match exact Pauli strings up to global
    Hermitian sign across 4--12q), accelerated via Python integer bitsets.
    When ``weighted=True``, weights each term's contribution by ``|c_k|``.
    """
    n = fham.n_qubits
    nstrings = 2 * n + 1
    vac = 2 * n

    # Extract non-zero non-identity Majorana terms (identical to hatt_mapper.py lines 103-107)
    terms = [(idxs, abs(coeff)) for idxs, coeff in fham.majorana_terms.items() if len(idxs) > 0 and abs(coeff) > 1e-12]
    m_terms = len(terms)

    if not weighted:
        # Build bitset per initial node: bit t is 1 iff node appears in terms[t]
        masks: Dict[int, int] = {i: 0 for i in range(nstrings)}
        for t_idx, (idxs, _) in enumerate(terms):
            bit = 1 << t_idx
            for mode in idxs:
                masks[mode] |= bit
    else:
        weights_arr = np.array([w for _, w in terms], dtype=np.float64)
        vec_masks: Dict[int, np.ndarray] = {i: np.zeros(m_terms, dtype=np.uint8) for i in range(nstrings)}
        for t_idx, (idxs, _) in enumerate(terms):
            for mode in idxs:
                vec_masks[mode][t_idx] = 1

    nodes = list(range(nstrings))
    mapping: Dict[int, Tuple[str, int]] = {}
    descendants = list(range(nstrings + n))
    ancestors = list(range(nstrings + n))

    for rnd in range(n):
        qubit_id = nstrings + rnd
        best_cost = float("inf")
        selection = None

        # Iterate in exact sorted order matching Python set/permutations determinism
        node_list = sorted(nodes)
        for xx in node_list:
            desc = descendants[xx]
            if desc == vac:
                continue
            if desc % 2 == 0:
                swap = False
                pair = desc + 1
            else:
                swap = True
                pair = desc - 1
            yy = ancestors[pair]
            for zz in node_list:
                if zz == xx or zz == yy:
                    continue
                x_node, y_node = (yy, xx) if swap else (xx, yy)
                if not weighted:
                    mx, my, mz = masks[x_node], masks[y_node], masks[zz]
                    cost = ((mx ^ my) | (my ^ mz)).bit_count()
                else:
                    mx, my, mz = vec_masks[x_node], vec_masks[y_node], vec_masks[zz]
                    cost = float(np.dot(((mx ^ my) | (my ^ mz)), weights_arr))
                if cost < best_cost:
                    best_cost = cost
                    selection = (x_node, y_node, zz)

        assert selection is not None
        x_sel, y_sel, z_sel = selection
        for node, op in zip(selection, ("X", "Y", "Z")):
            nodes.remove(node)
            mapping[node] = (op, qubit_id)
        nodes.append(qubit_id)
        descendants[qubit_id] = descendants[z_sel]
        ancestors[descendants[z_sel]] = qubit_id

        if not weighted:
            masks[qubit_id] = masks[x_sel] ^ masks[y_sel] ^ masks[z_sel]
        else:
            vec_masks[qubit_id] = vec_masks[x_sel] ^ vec_masks[y_sel] ^ vec_masks[z_sel]

    gammas: List[Majorana] = []
    for i in range(2 * n):
        xm = zm = 0
        cur = i
        while cur in mapping:
            op, cur = mapping[cur]
            q = cur - nstrings
            if op == "X":
                xm |= (1 << q)
            elif op == "Z":
                zm |= (1 << q)
            elif op == "Y":
                xm |= (1 << q)
                zm |= (1 << q)
        gammas.append((xm, zm, hermitian_phase(xm, zm)))

    label = "HATT-Weighted" if weighted else "HATT (Official)"
    return FermionMapping(label, n, gammas, metadata={"upstream": "acasta-yhliu/hattmapper@ecba157", "weighted": weighted})


def standalone_rsd(
    fham: FermionHamiltonian,
    alpha_avg: float = 0.35,
    preserve_comp_hf: bool = True,
    n_probes_per_seed: Optional[int] = None,
    seed: int = 42,
) -> FermionMapping:
    """Standalone 2-qubit randomized pair descent (Yang et al., 2026 style) without greedy polish.

    Runs one randomized pair-descent trajectory from each of ``{JW-Fiedler, JW, BK}`` inside
    the active Clifford subgroup and returns the best mapping for ``seed``.
    """
    n = fham.n_qubits
    helper = HAATTCSMapper(alpha_avg=alpha_avg, preserve_comp_hf=preserve_comp_hf, n_rsd_restarts=0, seed=seed)
    starts = [
        ("JW-Fiedler", jw_fiedler(fham).gammas),
        ("Jordan-Wigner", jordan_wigner(n).gammas),
        ("Bravyi-Kitaev", bravyi_kitaev(n).gammas),
    ]
    best_g, best_sc, best_sname, tot_evals, best_moves = None, float("inf"), "", 0, 0
    for idx, (sname, sg) in enumerate(starts):
        g, sc, mvs, _, evs = helper._rsd_descent(fham, sg, rng_seed=seed * 101 + idx, n_probes=n_probes_per_seed, polish=False)
        tot_evals += evs
        if sc < best_sc - 1e-12:
            best_g, best_sc, best_sname, best_moves = g, sc, sname, len(mvs)
    return FermionMapping(
        "RSD-5Class" if preserve_comp_hf else "RSD-9Class",
        n,
        best_g,
        metadata={"seed_mapping": best_sname, "seed": seed, "moves": best_moves, "evals": tot_evals, "objective_score": float(best_sc)},
    )


def yu_simulated_annealing(
    fham: FermionHamiltonian,
    n_steps: Optional[int] = None,
    n_restarts: int = 3,
    t_init: float = 0.12,
    t_final: float = 1e-4,
    alpha_avg: Optional[float] = None,
    preserve_comp_hf: bool = False,
    seed: int = 42,
) -> FermionMapping:
    """Multi-restart Metropolis Simulated Annealing Clifford optimizer (Yu et al., JCTC 2025 style).

    Scales proposal budget quadratically with qubit count (``n_steps = max(5000, 30 * n^2)``
    per restart across ``n_restarts = 3`` restarts). When ``alpha_avg is None`` (default),
    minimizes unweighted average Pauli weight ``w_avg``; when ``alpha_avg`` is specified,
    minimizes the composite objective ``L = w_L1 + alpha_avg * w_avg``. Finishes with a
    deterministic steepest-descent polish on the same objective.
    """
    n = fham.n_qubits
    if n > 63:
        raise ValueError(f"yu_simulated_annealing supports up to 63 qubits, got {n}")
    steps = n_steps if n_steps is not None else max(5000, 30 * n * n)
    eff_alpha = 1e6 if alpha_avg is None else float(alpha_avg)
    helper = HAATTCSMapper(alpha_avg=eff_alpha, preserve_comp_hf=preserve_comp_hf, n_rsd_restarts=0)

    init_seeds = [jw_fiedler(fham).gammas, jordan_wigner(n).gammas, bravyi_kitaev(n).gammas]
    move_kinds = ["CNOT", "CZ", "S_CNOT"] if preserve_comp_hf else ["CNOT", "CZ", "S_CNOT", "H_CNOT", "HS_CNOT", "SHS_CNOT"]

    global_best_score = float("inf")
    global_best_gammas = list(init_seeds[0])
    total_accepted = 0

    for r_i in range(max(1, n_restarts)):
        rng = random.Random(seed + r_i)
        gammas = list(init_seeds[r_i % len(init_seeds)])
        X, Z, W, C = helper._to_arrays(fham, gammas)
        m = len(W)
        if m == 0:
            return FermionMapping("Yu-SA", n, gammas)
        if alpha_avg is None:
            coeff_w = np.full(m, 1.0 / float(m), dtype=np.float64)
        else:
            coeff_w = C / float(np.sum(C)) + float(alpha_avg) / float(m)
        cur_score = float(np.dot(W, coeff_w))
        best_score = cur_score
        best_gammas = list(gammas)
        cool = (t_final / t_init) ** (1.0 / max(1, steps))
        temp = t_init

        for _ in range(steps):
            a = rng.randrange(n)
            b = rng.randrange(n - 1)
            if b >= a:
                b += 1
            kind = rng.choice(move_kinds)
            if kind in ("CZ", "H_CNOT", "SHS_CNOT") and a > b:
                a, b = b, a

            am, bm = np.uint64(1 << a), np.uint64(1 << b)
            xa = (X >> np.uint64(a)) & np.uint64(1)
            za = (Z >> np.uint64(a)) & np.uint64(1)
            x_b = (X >> np.uint64(b)) & np.uint64(1)
            z_b = (Z >> np.uint64(b)) & np.uint64(1)
            old_ab = ((xa | za) + (x_b | z_b)).astype(np.int8)

            if kind == "CNOT":
                new_ab = ((xa | (za ^ z_b)) + ((x_b ^ xa) | z_b)).astype(np.int8)
            elif kind == "CZ":
                new_ab = ((xa | (za ^ x_b)) + (x_b | (z_b ^ xa))).astype(np.int8)
            elif kind == "S_CNOT":
                zb_s = z_b ^ x_b
                new_ab = ((xa | (za ^ zb_s)) + ((x_b ^ xa) | zb_s)).astype(np.int8)
            elif kind == "H_CNOT":
                new_ab = ((za | (xa ^ z_b)) + ((x_b ^ za) | z_b)).astype(np.int8)
            elif kind == "HS_CNOT":
                zb_s = z_b ^ x_b
                new_ab = ((za | (xa ^ zb_s)) + ((x_b ^ za) | zb_s)).astype(np.int8)
            else:
                za_s = za ^ xa
                zb_s = z_b ^ x_b
                new_ab = ((za_s | (xa ^ zb_s)) + ((x_b ^ za_s) | zb_s)).astype(np.int8)

            dw = float(np.dot((new_ab - old_ab), coeff_w))
            if dw < 0.0 or rng.random() < math.exp(-dw / max(temp, 1e-12)):
                total_accepted += 1
                cur_score += dw
                if kind == "CNOT":
                    gammas = apply_cnot(gammas, a, b)
                    xa_m, zb_m = (X & am) != 0, (Z & bm) != 0
                    X ^= np.where(xa_m, bm, np.uint64(0))
                    Z ^= np.where(zb_m, am, np.uint64(0))
                elif kind == "CZ":
                    gammas = apply_cz(gammas, a, b)
                    xa_m, xb_m = (X & am) != 0, (X & bm) != 0
                    Z ^= np.where(xa_m, bm, np.uint64(0)) ^ np.where(xb_m, am, np.uint64(0))
                elif kind == "S_CNOT":
                    gammas = apply_cnot(apply_s_gate(gammas, b), a, b)
                    Z ^= np.where((X & bm) != 0, bm, np.uint64(0))
                    xa_m, zb_m = (X & am) != 0, (Z & bm) != 0
                    X ^= np.where(xa_m, bm, np.uint64(0))
                    Z ^= np.where(zb_m, am, np.uint64(0))
                elif kind == "H_CNOT":
                    gammas = apply_cnot(apply_hadamard(gammas, a), a, b)
                    xa_m, za_m = (X & am) != 0, (Z & am) != 0
                    X = (X & ~am) | np.where(za_m, am, np.uint64(0))
                    Z = (Z & ~am) | np.where(xa_m, am, np.uint64(0))
                    xa2_m, zb_m = (X & am) != 0, (Z & bm) != 0
                    X ^= np.where(xa2_m, bm, np.uint64(0))
                    Z ^= np.where(zb_m, am, np.uint64(0))
                elif kind == "HS_CNOT":
                    gammas = apply_cnot(apply_s_gate(apply_hadamard(gammas, a), b), a, b)
                    xa_m, za_m = (X & am) != 0, (Z & am) != 0
                    X = (X & ~am) | np.where(za_m, am, np.uint64(0))
                    Z = (Z & ~am) | np.where(xa_m, am, np.uint64(0))
                    Z ^= np.where((X & bm) != 0, bm, np.uint64(0))
                    xa2_m, zb2_m = (X & am) != 0, (Z & bm) != 0
                    X ^= np.where(xa2_m, bm, np.uint64(0))
                    Z ^= np.where(zb2_m, am, np.uint64(0))
                else:
                    gammas = apply_cnot(apply_s_gate(apply_hadamard(apply_s_gate(gammas, a), a), b), a, b)
                    Z ^= np.where((X & am) != 0, am, np.uint64(0))
                    xa_m, za_m = (X & am) != 0, (Z & am) != 0
                    X = (X & ~am) | np.where(za_m, am, np.uint64(0))
                    Z = (Z & ~am) | np.where(xa_m, am, np.uint64(0))
                    Z ^= np.where((X & bm) != 0, bm, np.uint64(0))
                    xa2_m, zb2_m = (X & am) != 0, (Z & bm) != 0
                    X ^= np.where(xa2_m, bm, np.uint64(0))
                    Z ^= np.where(zb2_m, am, np.uint64(0))
                if cur_score < best_score - 1e-12:
                    best_score = cur_score
                    best_gammas = list(gammas)
            temp *= cool

        if best_score < global_best_score - 1e-12:
            global_best_score = best_score
            global_best_gammas = list(best_gammas)

    pol_g, _, _, _, _ = helper._clifford_steepest_descent(fham, global_best_gammas)
    if alpha_avg is None:
        tag = "Yu-SA (5-Class)" if preserve_comp_hf else "Yu-SA (Unr. 9-Class)"
    else:
        tag = "SA-5Class (L)" if preserve_comp_hf else "SA-9Class (L)"
    return FermionMapping(
        tag,
        n,
        pol_g,
        metadata={"sa_steps_per_restart": steps, "n_restarts": n_restarts, "accepted": total_accepted, "alpha_avg": alpha_avg, "preserve_comp_hf": preserve_comp_hf},
    )


def compute_hamiltonian_metrics(
    qham: Dict[Tuple[int, int], float],
    compute_qwc: bool = True,
) -> Dict:
    """Compute exact unrounded Pauli weight, Trotter/qDRIFT CNOT, L1 norm, and greedy QWC metrics.

    Parameters
    ----------
    qham : dict
        Mapped qubit Hamiltonian ``{(x_mask, z_mask): coeff}``.
    compute_qwc : bool, default=True
        Whether to compute greedy largest-coefficient-first qubit-wise commuting (QWC) groups.
    """
    non_id = [(k, v) for k, v in qham.items() if k != (0, 0)]
    weights = [pauli_weight(x, z) for (x, z), _ in non_id]
    abs_c = [abs(v) for _, v in non_id]
    l1 = float(sum(abs_c))
    avg_wt = float(np.mean(weights)) if weights else 0.0
    l1_wt = float(sum(w * c for w, c in zip(weights, abs_c)) / l1) if l1 > 0 else 0.0
    trotter_cnot = int(sum(2 * max(0, w - 1) for w in weights))
    pure_z_l1 = float(sum(abs(v) for (x, z), v in non_id if x == 0 and z != 0))
    pure_z_frac = (pure_z_l1 / l1) if l1 > 0 else 0.0

    qwc_groups: Optional[int] = None
    if compute_qwc:
        ordered = sorted(non_id, key=lambda kv: abs(kv[1]), reverse=True)
        # Each group tracks union of X-bits and Z-bits for fast O(1) QWC compatibility check
        groups: List[List[int]] = []  # [gx, gz, gy]
        for (px, pz), _ in ordered:
            py = px & pz
            px_only = px ^ py
            pz_only = pz ^ py
            placed = False
            for grp in groups:
                gx, gz, gy = grp
                # QWC conflict on any qubit where two distinct non-I Paulis appear
                if ((px_only & (gz | gy)) | (pz_only & (gx | gy)) | (py & (gx | gz))) == 0:
                    grp[0] |= px_only
                    grp[1] |= pz_only
                    grp[2] |= py
                    placed = True
                    break
            if not placed:
                groups.append([px_only, pz_only, py])
        qwc_groups = len(groups)

    return {
        "n_pauli_terms": len(non_id),
        "avg_pauli_weight": avg_wt,
        "l1_weighted_pauli_weight": l1_wt,
        "max_pauli_weight": max(weights) if weights else 0,
        "trotter_1st_order_cnots": trotter_cnot,
        "qdrift_expected_cnots_per_sample": 2.0 * max(0.0, l1_wt - 1.0),
        "l1_norm": l1,
        "pure_z_l1_fraction": pure_z_frac,
        "qwc_measurement_groups": qwc_groups,
    }
