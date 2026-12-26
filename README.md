# `ha-att-cs` (v0.3.6): Hadamard-Free Fermion-to-Qubit Mappings for Quantum Chemistry

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25652363.svg)](https://doi.org/10.5281/zenodo.25652363)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

`ha-att-cs` (named after its initial *Hamiltonian-Adaptive Ternary-Tree and Clifford–Symplectic* prototype; distinct from the external `HATT` package) is a lightweight, **pure-NumPy-core** Python library and benchmark suite for coefficient-weighted Hadamard-free fermion-to-qubit mappings tailored to *ab initio* molecular electronic-structure Hamiltonians, with native **Qiskit 2.x** and **PennyLane** adapters, exact **$\mathbb{Z}_2$ qubit tapering**, reduced-CZ canonical graph-state reference synthesis, and linear/MST/Pauli-network Trotter compilation.

## What It Includes

- **`HFCSMapper`** (aliased as `HAATTCSMapper`): default 3-seed steepest descent (`{JW-Fiedler, JW, BK}`) + 5 fixed-seed 2-qubit randomized pair-descent (RSD) restarts + deterministic greedy polish inside the **complete 5-class Hadamard-free (monomial) Clifford subgroup** (`CNOT`, `CZ`, `S(target)-CNOT`; Proposition 1), guaranteeing **0 HF-CZ** in $\le 4.64\;\mathrm{s}$ across five independent base seeds at 24 qubits. Its fast local mode (`local_clifford_span=2`, $\le 0.15\;\mathrm{s}$) leads $8$--$16$q full-Hamiltonian Pauli-network heavy-hex routing ($0.80\times\mathrm{BK}$ depth, $0.86\times\mathrm{BK}$ CZ).
- **`hatt_official(fham, weighted=False|True)`**: upstream HATT (`acasta-yhliu/hattmapper@ecba157`, verified against committed golden fixtures in `tests/golden_hatt_ecba157.json`: exact Pauli strings up to global Hermitian sign across 4 systems from 4--12q) plus its ultra-fast coefficient-weighted variant `HATT-Weighted` ($\le 0.09\;\mathrm{s}$ at 24q).
- **`yu_simulated_annealing(fham, alpha_avg=None|0.35, preserve_comp_hf=False|True)`**: quadratically scaled 3-restart Metropolis SA optimizing $\bar{w}_{\mathrm{avg}}$ or $\mathcal{L}$ (`Yu-SA (5-Class)` delivers the lowest QWC counts, lowest post-$\mathbb{Z}_2$-tapering weight, and lowest 5-seed mean routed ADAPT-VQE error on 3/4 panels with 0 HF-CZ; `SA-5Class (L)` shows no statistically significant difference from `HFCS` on 4/4 routed qDRIFT panels).
- **`standalone_rsd`**: standalone 2-qubit randomized pair descent (`pair-RSD-5C`, inspired by multi-qubit RSD of Yang et al., 2026) inside the 5-class Hadamard-free subgroup without greedy polish.
- **`taper_z2_symmetries`**, **`hf_state_circuit`** (reduced-CZ graph-state synthesis), and **`trotter_circuit`** (`"linear"`, `"mst"`, `"pauli_network"`).

## Installation & Quickstart

```bash
pip install -e .                  # Pure-NumPy core only (Python 3.10+)
pip install -e ".[all,dev]"       # With Qiskit 2.x, PennyLane, PySCF, pytest
pip install -r requirements-benchmarks.txt  # Exact pinned manuscript environment
```

```python
import numpy as np
from ha_att_cs import (
    FermionHamiltonian,
    HFCSMapper,
    taper_z2_symmetries,
    compute_hamiltonian_metrics,
    hf_entanglement_bits,
)

h1 = np.array([[-1.25247749, 0.0], [0.0, -0.47593427]])
h2 = np.zeros((2, 2, 2, 2))
h2[0, 0, 0, 0], h2[1, 1, 1, 1] = 0.67449317, 0.69739706
h2[0, 0, 1, 1] = h2[1, 1, 0, 0] = 0.66347210
h2[0, 1, 0, 1] = h2[0, 1, 1, 0] = h2[1, 0, 0, 1] = h2[1, 0, 1, 0] = 0.18128752

fham = FermionHamiltonian.from_spatial_integrals(h1, h2, ecore=0.71377619, nelec=2)
mapping = HFCSMapper().optimize(fham)
assert hf_entanglement_bits(mapping).is_computational_basis
tap = taper_z2_symmetries(mapping, fham)
print("HFCS w_L1:", compute_hamiltonian_metrics(mapping.map_hamiltonian(fham))["l1_weighted_pauli_weight"])
print("Tapered qubits:", tap.n_qubits_original, "->", tap.n_qubits_tapered)
```

## Testing & Reproducibility

```bash
pytest -v --cov=ha_att_cs                          # 33 tests (~7 s, 95% coverage)
python benchmarks/run_v3_benchmarks.py             # Writes reproduced_v3_comprehensive_benchmarks.json
python benchmarks/run_v3_stochastic_5seed_sweep.py # Adds symmetric 5-seed spreads (schema v3.4) & Wilcoxon tests
python benchmarks/run_v3_routed_noise_and_qdrift.py # Writes reproduced_v3_routed_noise_and_qdrift.json
python benchmarks/run_v3_aer_5seed_and_tket.py     # Adds symmetric 5-seed Aer & external TKET PauliSimp benchmarks
python benchmarks/run_v3_v034_checks.py            # Adds 8q/10q TKET Trotter-error checks, Pass 1/2 traces & 5-seed No-S_CNOT
python benchmarks/run_v3_tuna9_live_hardware.py --dry-run  # Verifies 60 live QuTech Tuna-9 circuits (Statevector == 1.0)
python benchmarks/analyze_v3_tuna9_hardware.py             # Reproduces Tuna-9 stats, within-batch r & Q0 sensitivity
python benchmarks/generate_tuna9_figure.py                 # Writes reproduced_tuna9_figures/fig6_tuna9_live_hardware.pdf
python benchmarks/generate_qip_figures.py          # Writes reproduced_qip_figures/ (Figs. 1--5)
python benchmarks/generate_qip_tables.py           # Writes reproduced_qip_tables/ (Tables 1--6)
```

See [REPRODUCE.md](REPRODUCE.md) and [docs/api.md](docs/api.md) for details.
