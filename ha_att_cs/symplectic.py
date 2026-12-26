"""
Exact bitwise symplectic Pauli and Majorana algebra over F_2^{2n}.

Each Pauli or Majorana operator is represented as a 3-tuple
``(x_mask, z_mask, phase_pow)`` corresponding to

    P = (i ** phase_pow) * prod_{q=0}^{n-1} X_q^{x_q} Z_q^{z_q},

where bit ``q`` of ``x_mask`` (``z_mask``) encodes the X (Z) bit on qubit ``q``,
and ``phase_pow in {0, 1, 2, 3}``. Every Clifford update function implements
exact unitary Heisenberg conjugation ``g -> U g U^dagger`` including exact
``+/- 1`` phase signs, scaling to arbitrary qubit counts via Python big ints.
"""
from typing import List, Tuple

Majorana = Tuple[int, int, int]


def pauli_weight(x: int, z: int) -> int:
    """Return the Pauli weight (number of qubits with non-identity X, Y, or Z)."""
    return (x | z).bit_count()


def hermitian_phase(x: int, z: int) -> int:
    """Return canonical phase p in {0, 1, 2, 3} making ``i^p X^x Z^z`` Hermitian (+1 sign)."""
    return (x & z).bit_count() & 3


def pauli_mul(x1: int, z1: int, p1: int, x2: int, z2: int, p2: int) -> Majorana:
    """Multiply two symplectic Pauli operators ``(x1, z1, p1) * (x2, z2, p2)`` with exact phase."""
    swaps = (z1 & x2).bit_count()
    return x1 ^ x2, z1 ^ z2, (p1 + p2 + 2 * swaps) & 3


def pauli_anticommutes(x1: int, z1: int, x2: int, z2: int) -> bool:
    """Return True iff Pauli strings ``(x1, z1)`` and ``(x2, z2)`` anticommute."""
    return (((x1 & z2).bit_count() + (z1 & x2).bit_count()) & 1) == 1


def pauli_to_str(x: int, z: int, n: int, reverse: bool = False) -> str:
    """Convert ``(x, z)`` bitmasks to a length-``n`` Pauli string.

    Parameters
    ----------
    x, z : int
        Bitmasks for X and Z components.
    n : int
        Number of qubits.
    reverse : bool, default=False
        If False, orders qubits ``q_0 .. q_{n-1}`` (PennyLane order);
        if True, orders ``q_{n-1} .. q_0`` (Qiskit MSB-to-LSB order).
    """
    qs = range(n - 1, -1, -1) if reverse else range(n)
    out = []
    for q in qs:
        xb = (x >> q) & 1
        zb = (z >> q) & 1
        if xb == 0 and zb == 0:
            out.append("I")
        elif xb == 1 and zb == 0:
            out.append("X")
        elif xb == 0 and zb == 1:
            out.append("Z")
        else:
            out.append("Y")
    return "".join(out)


def verify_majorana_algebra(gammas: List[Majorana], n: int) -> bool:
    """Verify exact Majorana Clifford algebra ``{g_j, g_k} = 2 delta_{jk} I`` and ``g_j^2 = +I``."""
    if len(gammas) != 2 * n:
        raise ValueError(f"Expected {2 * n} Majorana operators, got {len(gammas)}")
    max_mask = (1 << n) - 1
    for j, (xj, zj, pj) in enumerate(gammas):
        if xj < 0 or zj < 0 or xj > max_mask or zj > max_mask:
            raise ValueError(f"Majorana {j} mask ({xj}, {zj}) exceeds {n}-qubit range [0, {max_mask}]")
        x2, z2, p2 = pauli_mul(xj, zj, pj, xj, zj, pj)
        if not (x2 == 0 and z2 == 0 and p2 == 0):
            raise AssertionError(f"Majorana {j} does not square to +I")
    for j in range(2 * n):
        xj, zj, _ = gammas[j]
        for k in range(j + 1, 2 * n):
            xk, zk, _ = gammas[k]
            if not pauli_anticommutes(xj, zj, xk, zk):
                raise AssertionError(f"Majoranas ({j}, {k}) commute!")
    return True


def apply_cnot(gammas: List[Majorana], c: int, t: int) -> List[Majorana]:
    """Apply exact unitary conjugation ``CNOT(c, t) g CNOT(c, t)^dagger`` to Majorana list."""
    if c == t:
        raise ValueError("CNOT control and target qubits must differ")
    cm, tm = 1 << c, 1 << t
    out: List[Majorana] = []
    for x, z, p in gammas:
        nx = x ^ (tm if (x & cm) else 0)
        nz = z ^ (cm if (z & tm) else 0)
        # In the i^p X^x Z^z convention, CNOT conjugation preserves p identically for all 16 inputs.
        out.append((nx, nz, p))
    return out


def apply_cz(gammas: List[Majorana], a: int, b: int) -> List[Majorana]:
    """Apply exact unitary conjugation ``CZ(a, b) g CZ(a, b)^dagger`` to Majorana list."""
    if a == b:
        raise ValueError("CZ qubits must differ")
    am, bm = 1 << a, 1 << b
    out: List[Majorana] = []
    for x, z, p in gammas:
        xa = 1 if (x & am) else 0
        xb = 1 if (x & bm) else 0
        nz = z ^ (bm if xa else 0) ^ (am if xb else 0)
        np_pow = (p + 2 * (xa & xb)) & 3
        out.append((x, nz, np_pow))
    return out


def apply_hadamard(gammas: List[Majorana], q: int) -> List[Majorana]:
    """Apply exact unitary conjugation ``H(q) g H(q)^dagger`` to Majorana list."""
    qm = 1 << q
    out: List[Majorana] = []
    for x, z, p in gammas:
        xb = 1 if (x & qm) else 0
        zb = 1 if (z & qm) else 0
        nx = (x & ~qm) | (qm if zb else 0)
        nz = (z & ~qm) | (qm if xb else 0)
        np_pow = (p + 2 * (xb & zb)) & 3
        out.append((nx, nz, np_pow))
    return out


def apply_s_gate(gammas: List[Majorana], q: int) -> List[Majorana]:
    """Apply exact unitary conjugation ``S(q) g S(q)^dagger`` to Majorana list."""
    qm = 1 << q
    out: List[Majorana] = []
    for x, z, p in gammas:
        if x & qm:
            out.append((x, z ^ qm, (p + 1) & 3))
        else:
            out.append((x, z, p))
    return out
