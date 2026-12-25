#!/bin/sh
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1; PY=${PY:-python3}; mkdir -p results/raw figures
$PY sanity.py > results/sanity.txt
for j in G1 G2 G3 G4 G5 G8 N2 N5; do $PY exp_theory.py $j > results/log_$j.txt || echo "$j failed"; done
$PY extra_offset.py > results/offset.txt
$PY run_all.py 1 20 N4 N3 EST AMO
seq 1 20 | xargs -P 6 -I{} $PY exp_amend.py N3 {} > /dev/null
seq 1 20 | xargs -P 8 -I{} $PY exp_amend.py N4 {} > /dev/null
$PY exp_amend2.py > results/amend2.txt
$PY summary.py 1 20 > results/summary.txt
# additional machine-learning runs, outside the fixed protocol
for j in PINN AMO; do seq 1 20 | xargs -P 8 -I{} $PY exp_ml_extra.py $j {} > /dev/null; done
$PY figures.py models nets flow ml pair rank blind cert est offset
