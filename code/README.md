# Code
Python 3 with numpy, scipy, numba, matplotlib (used: numpy 2.5.5, scipy 1.18.1).

| File | Purpose |
|---|---|
| hms_core.py | Inversion model: RK4 with exact sensitivities, equilibrium matrix, self-stress basis, kernel K |
| ref_solver.py | Independent reference solver (separate force code): Newmark, DOP853, static path, three strain laws |
| certify.py | Stability certificate (Theorem 6) |
| ident.py, baselines.py | Estimator; free, linearised and network baselines |
| models.py | Structures N1 to N5 |
| exp_theory.py JOB | Deterministic tests G1 to G5, G8, N2, N5 |
| exp_id.py JOB SEED | N4 (G6, G7), N3 (G9), EST (estimators), AMO (amortised network) |
| exp_amend.py N3 SEED | Amendment 1 (misfit rule and restarts) |
| exp_amend2.py | Amendment 2: taut pair of test G2 with an assertion, tension-only pair, distance D of Proposition 1 |
| certify_strict.py | Certificate of Amendment 2: equilibrium residual added to the condition, tolerance 1e-12 |
| extra_offset.py | Mast head of finite width (outside the protocol) |
| exp_ml_extra.py JOB SEED | Networks with and without force sensors, training history (outside the protocol) |
| sanity.py, dev_*.py | Verification of sensitivities and integrators; development |
| summary.py 1 20, figures.py NAME | Tables and figures |

Everything: `sh run_everything.sh` (about 10 minutes on 8 cores). Protocol and amendment: ../protocol.md. Hashes at freezing: ../FROZEN_HASHES.txt.
Raw results: results/raw/*.json (AM prefix: amendment); results/dev: development seeds; results/raw_ml: the runs of exp_ml_extra.py.
