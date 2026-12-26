# Reproducing All `ha-att-cs` v0.3.6 Verification Tests, Live Hardware Archive, Tables, and Figures

Every benchmark table, 3-seed averaged $\alpha_{\mathrm{avg}}$ sensitivity sweep, exact $\mathbb{Z}_2$ tapering table, symmetric 3-layout 15-seed IBM heavy-hex transpilation (all 19 rows with all 3 candidate medians/IQRs + winning 15-seed arrays, plus symmetric 5-base-seed runs across the 6 primary stochastic methods), symmetric 12-method + 5-seed `HFCS` Aer qDRIFT/VQE benchmark (with paired 95\% CIs, paired $t$-tests, non-parametric Wilcoxon signed-rank tests, and Holm--Bonferroni adjusted $p$-values), and figure is reproduced programmatically from archived JSONs (schema v3.4). By default **every** benchmark, table, and figure script writes to separate `reproduced_*` paths so committed manuscript JSONs, figures, and tables are never overwritten unless `--out` / `--out-dir` / `--out-comp-json` / `--out-aer-json` is explicitly passed.

## 1. Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e . && pip install -r requirements-benchmarks.txt
```

## 2. Exact Artifact-to-Command Map

| Artifact | Command (run from `ha_att_cs_pkg/` root) | Approximate Runtime |
| :--- | :--- | :---: |
| **Verification Test Suite** (4-valued symplectic algebra, exhaustive 720-element $\mathrm{Sp}(4,\mathbb{F}_2)$ completeness, exact 5-class weight-1 support preservation over all 16 two-qubit Paulis, committed golden `hattmapper@ecba157` Pauli-string equality across 4--12q, exact `HFCSMapper.optimize()` reference-energy check, reduced-CZ graph-state synthesis incl. 24q 2-CZ GHZ check, exact $\mathbb{Z}_2$ tapering FCI check, non-diagonal QWC Pauli-network unitary check, CLI smoke tests, Qiskit/PennyLane/PySCF integration) | `pytest -v --cov=ha_att_cs` | ~7 s |
| **Base-Seed 19-Row Algebraic + 15-Seed Heavy-Hex + 3-Seed $\alpha_{\mathrm{avg}}$ Sweep + 19-Row $\mathbb{Z}_2$ Tapering + 5-Seed HFCS Spread** (writes `benchmarks/data/reproduced_v3_comprehensive_benchmarks.json`) | `python benchmarks/run_v3_benchmarks.py --workers 6` | ~37 min |
| **Aer qDRIFT (Holm--Bonferroni) & Routed Qubit-ADAPT-VQE** (12 methods + 5-seed HFCS; writes `benchmarks/data/reproduced_v3_routed_noise_and_qdrift.json`) | `python benchmarks/run_v3_routed_noise_and_qdrift.py --workers 3` | ~18 min |
| **Symmetric 5-Seed Sweep Across All 6 Primary Stochastic Methods + Wilcoxon Cross-Check + 8q VQE Diagnostics** (schema v3.4; writes `benchmarks/reproduced_v3_*.json` by default) | `python benchmarks/run_v3_stochastic_5seed_sweep.py --workers 8` | ~56 min |
| **Symmetric 5-Seed Aer Noise Sweep (All 5 Stochastic Methods) + External Quantinuum `pytket` (`TKET PauliSimp`) Heavy-Hex Compiler Benchmark (7 Full 8--16q Systems)** (writes `benchmarks/data/reproduced_v3_*.json` by default) | `python benchmarks/run_v3_aer_5seed_and_tket.py --workers 6` | ~12 min |
| **Non-Commuting 8q/10q First-Order Trotter Error Validation (Sequential vs. TKET `PauliSimp`), Pass 1/2 Convergence Traces, and 5-Seed `HFCS (No-S_CNOT)` Ablation Sweep** (writes `benchmarks/data/reproduced_v3_*.json` by default) | `python benchmarks/run_v3_v034_checks.py --workers 8` | ~6 min |
| **Live QuTech `Tuna-9` Interleaved 8-Qubit Superconducting Hardware Validation** (requires `quantuminspire>=4.3` + `qiskit-quantuminspire`; `--dry-run` verifies all 60 compiled circuits locally against `Statevector == 1.000000`; live run archives complete `full_counts` for all 14 batches × 5 circuits × 4,096 shots to `benchmarks/data/reproduced_v3_tuna9_live_hardware.json` by default) | `python benchmarks/run_v3_tuna9_live_hardware.py --dry-run` | ~20 s (live: ~11 min) |
| **Live Tuna-9 Full-Histogram Statistics & `Q0` Sensitivity Audit** (reads all 70 complete raw count histograms in `benchmarks/data/v3_tuna9_live_hardware.json`; reproduces within-batch correlations, `Q0` target/error diagnostics, exact post-hoc `Q0`-ignored 7-qubit survival, and equal-CZ placement checks) | `python benchmarks/analyze_v3_tuna9_hardware.py` | < 1 s |
| **Live Tuna-9 Hardware Figure (Fig. 6)** (reads `benchmarks/data/v3_tuna9_live_hardware.json`, writes `benchmarks/reproduced_tuna9_figures/` by default) | `python benchmarks/generate_tuna9_figure.py` | ~1 s |
| **QIP Manuscript Figures (Figs. 1--5)** (writes `benchmarks/reproduced_qip_figures/` by default; pass `--out-dir` to target manuscript dir) | `python benchmarks/generate_qip_figures.py` | ~3 s |
| **QIP Manuscript Tables (Tables 1--6)** (writes `benchmarks/reproduced_qip_tables/` by default; pass `--out-dir` to target manuscript dir) | `python benchmarks/generate_qip_tables.py` | < 1 s |
| **Legacy arXiv Preprint Figures & Tables** (writes `benchmarks/reproduced_figures/` and `benchmarks/reproduced_tables/`) | `python benchmarks/generate_all_figures.py && python benchmarks/generate_latex_tables.py` | ~3 s |
