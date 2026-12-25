# Hidden prestress in elastic lattices: identifiability and certified stability

Code, protocol and result files for the manuscript

> A V Shreyas, M B Ananthayya, P K Umesha, "Can Machine Learning Infer the Internal Forces of Lattice Structures From Vibration? Exact Identifiability, Sensor Selection, and Certified Stability" (in preparation).

The study asks which changes of stiffness and prestress of a lattice of elastic bars can be detected from vibration records, how many force sensors resolve the rest, and what can be guaranteed about stability from uncertain identified parameters. All records are simulated.

| Path | Contents |
|---|---|
| `protocol.md` | Test protocol fixed before the confirmatory runs, with its amendments |
| `FROZEN_HASHES.txt` | SHA-256 hashes of the protocol and code at freezing |
| `code/` | Python code; see `code/README.md` for the files and how to run them |
| `code/results/` | Result files of all runs (seeds 1 to 20) |
| `code/figures/` | Figures of the manuscript |

Requirements: Python 3 with numpy, scipy, numba and matplotlib.

```
cd code
sh run_everything.sh
```

Archived version 1.0.1: https://doi.org/10.5281/zenodo.25637653 (all versions: https://doi.org/10.5281/zenodo.25636995).

Licence: MIT (see `LICENSE`).
