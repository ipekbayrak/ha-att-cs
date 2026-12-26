"""PennyLane integration adapter for ``ha_att_cs``."""
from typing import Dict, List, Union
from .mapper import FermionHamiltonian, FermionMapping
from .symplectic import pauli_to_str


def to_pennylane_hamiltonian(
    mapping: FermionMapping,
    fham: FermionHamiltonian,
    as_dict: bool = False,
) -> Union[object, Dict[str, object]]:
    """Convert a mapped ``FermionHamiltonian`` into a PennyLane Hamiltonian.

    Parameters
    ----------
    mapping : FermionMapping
        Verified fermion-to-qubit mapping.
    fham : FermionHamiltonian
        Fermionic Hamiltonian.
    as_dict : bool, default=False
        If ``True``, always return the dependency-free wire-ordered dictionary
        ``{"coeffs": [...], "pauli_words": [...], "n_wires": n}`` (wire ``0`` = qubit ``0``).
        If ``False`` (default), return a native ``qml.Hamiltonian`` object and raise
        ``ImportError`` if ``pennylane`` is not installed.
    """
    qham = mapping.map_hamiltonian(fham)
    n = mapping.n_qubits
    coeffs: List[float] = []
    words: List[str] = []
    for (x, z), coeff in qham.items():
        coeffs.append(float(coeff))
        words.append(pauli_to_str(x, z, n, reverse=False))

    if as_dict:
        return {"coeffs": coeffs, "pauli_words": words, "n_wires": n}

    try:
        import pennylane as qml
    except ModuleNotFoundError as exc:
        raise ImportError(
            "PennyLane is required for native qml.Hamiltonian export. "
            "Install it via `pip install ha-att-cs[pennylane]` or pass `as_dict=True`."
        ) from exc

    obs = []
    for w in words:
        factors = []
        for wire, ch in enumerate(w):
            if ch == "X":
                factors.append(qml.PauliX(wire))
            elif ch == "Y":
                factors.append(qml.PauliY(wire))
            elif ch == "Z":
                factors.append(qml.PauliZ(wire))
        if not factors:
            obs.append(qml.Identity(0))
        elif len(factors) == 1:
            obs.append(factors[0])
        else:
            obs.append(qml.prod(*factors))
    return qml.Hamiltonian(coeffs, obs)
