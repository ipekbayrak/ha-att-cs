# Contributing to `ha-att-cs`

Contributions, bug reports, feature requests, and benchmark additions are warmly welcomed!

## Reporting Issues & Seeking Support
- **Bug reports & questions:** Open a GitHub Issue using the provided templates (`Bug Report` or `Feature Request`) at https://github.com/ipekbayrak/ha-att-cs/issues.
- Include your Python version, OS, optional packages installed (`qiskit`, `pennylane`, `pyscf`), and a minimal script reproducing the issue.

## Development Workflow
1. Fork the repository and create a feature branch:
   ```bash
   git checkout -b feat/my-improvement
   ```
2. Install the package in editable mode with test dependencies:
   ```bash
   pip install -e ".[dev]"
   ```
   *(On Linux/macOS, you can also install `pip install -e ".[all,dev]"` to include `pyscf` and `pennylane`.)*
3. Run the automated test suite and verify coverage:
   ```bash
   pytest -v --cov=ha_att_cs --cov-report=term-missing
   ```
4. Ensure all new public functions include NumPy-style docstrings, type annotations, and unit tests preserving exact Majorana anticommutation (`verify_majorana_algebra`).
5. Open a Pull Request describing the motivation, changes, and test results.

## Code of Conduct
All interactions in this repository are governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
