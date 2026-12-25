# Protocol (to be frozen before confirmatory runs, 25 December 2026)
Development seed 101. Confirmatory seeds 1 to 20. Records come from `ref_solver.py` (Newmark, separate force code, smaller time step); inversion uses `hms_core.py` (RK4 with variational equations). White noise, a stated percentage of each channel's RMS. Every run is reported. No setting is changed after freezing; any change is a dated amendment.

Models. N1 star nodes. N2 X-braced cantilever, 15 bars. N3 guyed pole, two guy levels, 10 bars, dim K = 3. N4 shallow four-bar node, H = 0.02, all strains elastic for steel. N5 self-supporting 3D tower, 102 bars.

| Gate | Test | Pass |
|---|---|---|
| G1 | Kernel dimension against formula, 200 random 2D and 3D lattices incl. coplanar and collinear anchors | 200 of 200, singular-value gap >= 1e4 |
| G2 | N3: states 75 % apart along K, reference solver; (a) every bar taut, (b) displacement >= 0.3 of the guy-level height, bilateral bars | relative record difference < 1e-9 |
| G3 | N3: rank loss with layouts top-x, mid-y, top-xyz, mid-xyz at two amplitudes | = 3 in all eight |
| G4 | N3: gauge sets {2,3,6}, {0,2,6} (condition met) and {2,4,6}, {2,6} (not met) | full rank / deficient as predicted |
| G5 | N4: slope of relative sensitivity of the x-record to the hidden stiffness against amplitude | 2.0 +/- 0.1 |
| G6 | N4, x and y sensors, noise 0.3, 1, 3 %, 20 seeds: 95 % certificate against critical load of the reference solver | false certificates <= 6 of 60 |
| G7 | Same runs at 1 %: certified / true | median >= 0.5 |
| G8 | N1 guyed node with bars compensated by Theorem 2: record difference against prestrain and against load, Hencky | both slopes 1.0 +/- 0.1; Green below 1e-9 |
| G9 | N3 with gauges {2,3,6} (1 % noise), lateral load: certified load for "all guys taut and stable" against the reference solver, noise 1 %, 20 seeds; the same without gauges | false <= 3 of 20 with gauges; no certificate without |
Also reported without a gate: N4 with the x sensor only (is any certificate issued?), N2 and N5 conditioning, comparison of estimators on N3 (all bars free; projected; linearised model; soft-penalty network) and an amortised network on the guyed node, coverage of the 95 % sets, mass error of 1 %.
Certificates treat bars as bilateral on N4 and check tautness on N3. Confidence sets are linearised Gaussian ellipsoids; K is unrestricted in them unless gauges are used.
Changes from PLAN.md: G9 added; G8 uses the closed-form compensation; the single-node tower case became N4; spatial dome dropped.

## Status at freezing
Seen before freezing: G1 to G5 and G8 are deterministic checks and were run during development (all passed); they are repeated after freezing, G1 with a new random stream (base seed 50000). Development seeds used for the statistical part: 101 to 106 and 111 to 118. Seeds 101 to 106 exposed an integration error in the inversion code (step 0.1; 1.3e-4 of the record, about three standard errors over a record), which made the 95 % sets too narrow in effect (14 of 18 covered). The steps were halved for N4 and N3 and the certificate step limit raised to 8000 before freezing. Confirmatory seeds 1 to 20 have not been run.
Added before freezing: N4 with +1 % and -1 % mass error at 1 % noise, no gate, expected to break coverage.

## Amendment 1 (25 December 2026, after the confirmatory runs of N3 and N4)
In G9, 8 of 20 fits stopped at a reduced misfit above 1.1 (seeds 1, 3, 6, 8, 11, 12, 19, 20), so the confidence set was not valid for them; six of the eight still received a certificate (none false). A misfit rule was missing. Added: a fit is accepted only if its reduced misfit is at most 1.1, and up to 12 starts (first the original, then EA +/-10 %, prestress +/-50 %, fixed random stream 9000+seed) are tried on the same data (`exp_amend.py`). The original results are kept and reported beside these. The same rule applied to N4 with a mass error rejects a run when its misfit exceeds 1.1.
G5: the frozen text did not give the amplitude range. Five of the six intervals give slopes 2.00 to 2.04; the sixth (peak horizontal displacement 1.9 H) gives 0.91. Reported as met only in the small-amplitude range.

## Amendment 2 (25 December 2026, after the internal review)
G2(a) was not met as written: at the frozen load (4e-4) one state has guys in compression for part of the record (minimum guy force -3.8e-4), so the run used bilateral bars. It is replaced by the same pair at load 1.5e-4, with an assertion that every guy stays in tension (`exp_amend2.py`). The original output is kept (results/G2_pairs.csv). Added without a gate: the pair at 4e-4 with tension-only guys, and the distance D of Proposition 1 for the two ends of the N4 family under the single-sensor test.
Certificate code: the nominal equilibrium residual is now added to condition (c2) and its tolerance tightened from 1e-10 to 1e-12 (`certify_strict.py`); N4 and N3 are recomputed with it on the same data (AMN4, AMN3), with the N3 fits of Amendment 1. Original outputs are kept.
