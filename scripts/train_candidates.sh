#!/bin/bash
# Train candidate solvers, three at a time, then run each through the gate. Works offline.
# Safe to run again: finished runs are skipped and the rest resume from their checkpoints.
# Usage: nohup bash scripts/train_candidates.sh SEED [SEED ...] &
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
running=0
for seed in "$@"; do
    name="candidate_$seed"
    if [ ! -f "runs/$name/fidelity.json" ]; then
        .venv/bin/python -m maxcut.train --seed "$seed" --levels 2 --steps 25000 --train-graphs 40000 \
            --planted 0.3 --near-miss 0.3 --aux-weight 0.5 --out "runs/$name" >> "runs/$name.log" 2>&1 < /dev/null &
        running=$((running + 1))
        if [ "$running" -ge 3 ]; then
            wait
            running=0
        fi
    fi
done
wait
for seed in "$@"; do
    .venv/bin/python scripts/solver_gate.py --run "runs/candidate_$seed"
done
