#!/bin/bash
# Reference-seed worker pool (Nov 14, Max: "Add more runners"). Each worker walks seeds 106-110 x 8 solvers and claims a
# pair with an atomic mkdir under results/paper_baselines/.claims before running it, so no pair runs twice. Pairs with
# a summary are skipped. Normal priority (not background QoS). Waits while thermal pressure is 2 or more.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
W=${1:-0}
CLAIMS=results/paper_baselines/.claims
mkdir -p $CLAIMS
for seed in 106 107 108 109 110; do
  for s in candidate_14 candidate_26 candidate_28 candidate_33 candidate_39 candidate_44 candidate_50 candidate_51; do
    out="results/paper_baselines/reference_seed$seed"
    [ -f "$out/$s/summary.json" ] && continue
    mkdir "$CLAIMS/${seed}_$s" 2>/dev/null || continue
    while [ "$(notifyutil -g com.apple.system.thermalpressurelevel | awk '{print $2}')" -ge 2 ]; do sleep 60; done
    mkdir -p "$out"
    echo "$(date '+%F %T') start $s seed $seed (worker $W)"
    caffeinate -i .venv/bin/python scripts/paper_baselines.py --run "runs/$s" --reports-seed 10000 \
        --seed "$seed" --only reference --out "$out" > "$out.$s.log" 2>&1
    echo "$(date '+%F %T') done $s seed $seed exit $? (worker $W)"
  done
done
echo "$(date '+%F %T') worker $W all done"
