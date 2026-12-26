---
title: 'ha-att-cs: Coefficient-Weighted Hadamard-Free Clifford-Symplectic Fermion-to-Qubit Encodings with Guaranteed Zero-CZ Reference Preparation'
tags:
  - Python
  - quantum computing
  - quantum chemistry
  - fermion-to-qubit mapping
  - Qiskit
  - PennyLane
authors:
  - name: Mustafa Ipekbayrak
    affiliation: 1
affiliations:
  - name: Independent Researcher, Adana, Turkey
    index: 1
date: 25 December 2026
bibliography: paper.bib
---

# Summary

`ha-att-cs` (v0.3.4) is a pure-NumPy-core Python library for constructing and benchmarking exact, coefficient-weighted fermion-to-qubit mappings tailored to *ab initio* molecular Hamiltonians. Unlike static encodings—Jordan–Wigner [@jordan1928], Parity [@seeley2012], Bravyi–Kitaev [@bravyi2002], and balanced ternary trees [@jiang2020]—which ignore integral magnitudes, `ha-att-cs` optimizes $\mathcal{L} = \bar{w}_{L_1} + 0.35\,\bar{w}_{\mathrm{avg}}$, where $\bar{w}_{L_1} = \sum_k |c_k| w(P_k) / \sum_k |c_k|$ governs expected qDRIFT CNOT cost $2(\bar{w}_{L_1}-1)$ [@campbell2019qdrift] and bounds readout attenuation.

Its default optimizer `HFCSMapper` (aliased as `HAATTCSMapper`) starts from three 0-CZ computational-basis seeds (`JW-Fiedler`, `Jordan-Wigner`, `Bravyi-Kitaev`) [@fiedler1973; @barcza2011] and combines deterministic steepest descent with five fixed-seed 2-qubit randomized pair-descent (RSD) restarts [@yang2026rsd] and greedy polish inside the complete 5-class Hadamard-free Clifford subgroup `{CNOT, CZ, S(target)-CNOT}` [@dehaene2003; @bravyi2021maslov; @corcoles2013]. This guarantees strictly 0 two-qubit CZ gates for every occupation-number reference determinant while scaling to 63 qubits ($\le 4.64\;\mathrm{s}$ across five independent base seeds at 24 qubits), and offers a fast local mode (`local_clifford_span=2`, $\le 0.15\;\mathrm{s}$). The library also includes upstream `hatt_official` (verified against committed golden fixtures from `acasta-yhliu/hattmapper@ecba157`: exact Pauli strings up to global Hermitian sign across 4--12q) [@liu2025hatt], coefficient-weighted `HATT-Weighted`, quadratically scaled Metropolis `yu_simulated_annealing` [@yu2025clifford], `standalone_rsd`, exact $\mathbb{Z}_2$ tapering [@bravyi2017tapering], reduced-CZ canonical graph-state synthesis [@vandennest2004], Pauli-network Trotter compilation [@li2022paulihedral], and native **Qiskit 2.x** [@javadiabhari2024qiskit] and **PennyLane** [@bergholm2018pennylane] adapters.

# Statement of Need

Quantum-chemistry developers face severe two-qubit gate and measurement bottlenecks [@mcardle2020quantum]. Logarithmic-depth trees compress worst-case Pauli weight to $O(\log n)$, but spread high-magnitude diagonal occupation ($n_p$) and Coulomb ($n_p n_q$) terms—carrying $49.2\%$–$82.5\%$ of total Hamiltonian $L_1$ norm across molecular active spaces—onto heavier multi-qubit strings, while unrestricted Clifford searches can entangle reference determinants. Practitioners need a fast, dependency-minimal package that compresses $\bar{w}_{L_1}$, guarantees 0-CZ reference states, supports $\mathbb{Z}_2$ tapering, and exports topology-aware circuits without heavy solvers.

# State of the Field

Recent methods introduce hardware-graph trees (Bonsai [@miller2023bonsai], Treespilation [@miller2024treespilation]), SAT compilation (Fermihedral [@liu2024fermihedral]), adaptive ternary trees (HATT [@liu2025hatt]), entanglement-reducing trees [@parelladilme2024], Clifford simulated annealing (Yu et al. [@yu2025clifford]), transpiled-depth search [@delabastida2025], randomized subsystem descent [@yang2026rsd], heavy-hex Hubbard layouts [@esposito2026heavyhex], and Pauli-network compilers (Paulihedral [@li2022paulihedral]). Mainstream packages—OpenFermion [@mcclean2020openfermion], Qiskit Nature [@qiskit_nature], and PennyLane [@bergholm2018pennylane]—do not ship a pure-NumPy Hadamard-free Clifford optimizer unifying coefficient-weighted search, guaranteed 0-CZ reference states, $O(n^2)$ entanglement diagnostics [@fattal2004], exact $\mathbb{Z}_2$ tapering, and multi-compiler Trotter export. `ha-att-cs` fills this gap with `numpy` as its sole core dependency.

# Software Design

The library comprises five modules:

1. **`ha_att_cs.symplectic`:** Bit-packed `uint64` Majorana algebra ($n \le 63$, 4-valued phase $i^p \in \{\pm 1, \pm i\}$) and canonical anticommutation checks.
2. **`ha_att_cs.mapper`:** Validated `FermionHamiltonian` builders, standard/Fiedler encodings, exact $O(Mn)$ stabilizer reference energy, `hatt_official`, `yu_simulated_annealing`, `standalone_rsd`, and `HFCSMapper`.
3. **`ha_att_cs.tapering`:** Exact Bravyi et al. $\mathbb{Z}_2$ qubit tapering with reference-energy verification.
4. **`ha_att_cs.qiskit_adapter`:** `SparsePauliOp` export, $O(n^2)$ `hf_entanglement_bits`, reduced-CZ graph-state `hf_state_circuit`, and `"linear"`, `"mst"`, or CNOT-cancelling `"pauli_network"` `trotter_circuit`.
5. **`ha_att_cs.pennylane_adapter`:** Native `qml.Hamiltonian` export (wire 0 = qubit 0) with explicit `as_dict=True` mode.

```python
from ha_att_cs import FermionHamiltonian, HFCSMapper, hf_entanglement_bits, taper_z2_symmetries

fham = FermionHamiltonian.from_spatial_integrals(h1, h2, ecore, nelec=6)
mapping = HFCSMapper().optimize(fham)  # 5-class Hadamard-free: 0 HF-CZ
assert hf_entanglement_bits(mapping).is_computational_basis
tapered = taper_z2_symmetries(mapping, fham)
```

A 32-test `pytest` suite (95% coverage, $\sim 7\;\mathrm{s}$) verifies all 16 two-qubit Pauli matrices, exhaustive 720-element $\mathrm{Sp}(4,\mathbb{F}_2)$ completeness, committed golden `hattmapper@ecba157` Pauli-string equality, reduced-CZ graph-state synthesis (including exact 24-qubit `StabilizerState` verification of 2-CZ 3-qubit GHZ states), exact $\mathbb{Z}_2$ tapering FCI eigenvalues, non-diagonal QWC Pauli-network unitary equivalence, $16\times 16$ PennyLane wire ordering, and PySCF [@sun2020pyscf] integration.

# Research Impact Statement

Across 11 molecular benchmarks ($8$–$24$ qubits, 19 configurations under a symmetric 3-layout heavy-hex protocol, with symmetric 5-base-seed averages for the 6 primary stochastic methods), `HFCSMapper` beats all 9 standard and non-$\mathcal{L}$ baselines—including upstream `HATT`, scaled `Yu-SA`, and `Bonsai-HH`—on $11/11$ systems in $\bar{w}_{L_1}$ ($0.668\times\mathrm{BK}$, per-seed range $[0.657,0.678]$) and $\mathcal{L}$ ($0.723\times\mathrm{BK}$), sits modestly ahead of `SA-5Class (L)` ($0.678\times\mathrm{BK}$, $8\text{W}/1\text{T}/2\text{L}$, Welch $p\approx 0.07$), ties equal-budget `RSD-5Class (Best-3)` ($0.669\times\mathrm{BK}$, $4.45\;\mathrm{s}$), and trails higher-budget `RSD-5Class (Best-5)` ($0.658\times\mathrm{BK}$, $7.21\;\mathrm{s}$) by $1.5\%$. In geometric mean, all $\mathcal{L}$-weighted methods beat non-$\mathcal{L}$ baselines on $8$--$16$q Full-Hamiltonian Sequential routing ($0.61$--$0.67\times\mathrm{BK}$ vs.\ $0.70\times\mathrm{BK}$, with `HFCS` tying `RSD-Best5` at $0.63/0.67$), `HFCS (Span-2 Local)` ($0.15\;\mathrm{s}$) leads $8$--$16$q Full Pauli-network routing ($0.80/0.86\times\mathrm{BK}$), `RSD-Best5` leads $20$--$24$q Top-600 Sequential routing ($0.49/0.59\times\mathrm{BK}$), and `Yu-SA (5-Class)` leads QWC groups ($0.593\times\mathrm{BK}$), post-tapering $\bar{w}_{L_1}$ ($0.755\times\mathrm{BK}$), and $3/4$ single-seed routed ADAPT-VQE panels. On 12-method Heron r2 routed qDRIFT ($8$–$10$q, 5 HFCS seeds), `HFCS` ties `SA-5Class (L)` statistically on all 4 panels; under full 44-test Holm--Bonferroni correction (paired $t$-tests and non-parametric Wilcoxon signed-rank tests), both seed 42 and 5-seed mean beat non-$\mathcal{L}$ baselines on $31/32$ comparisons (plain `JW` on 10q linear is non-significant at $p_{\mathrm{Holm}}=0.247/0.378$; within the 32-test non-$\mathcal{L}$ subset, paired $t$-tests pass $32/32$ at $p_{\mathrm{Holm}}\le 0.038$ while Wilcoxon passes $32/32$ [seed 42] and $31/32$ [5-seed mean, $p=0.058$]).

# Funding & AI Usage Disclosure

This independent research received no external funding. AI coding assistants assisted with refactoring, testing, and editing under author supervision; independent LLM audits verified proofs and numerical provenance. All algorithms, tests, and benchmarks were verified directly by the author.

# References
