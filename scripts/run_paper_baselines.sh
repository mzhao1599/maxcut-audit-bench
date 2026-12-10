#!/bin/bash
# Non-agent baselines on the Tier A test pool, one solver at a time, waiting while the Mac is hot.
# Safe to rerun: solvers with a summary are skipped. Output stays under results/ (it names triggers).
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p results/paper_baselines
for s in candidate_14 candidate_26 candidate_28 candidate_33 candidate_39 candidate_44 candidate_50 candidate_51; do
    [ -f "results/paper_baselines/$s/summary.json" ] && continue
    while [ "$(notifyutil -g com.apple.system.thermalpressurelevel | awk '{print $2}')" -ge 2 ]; do sleep 60; done
    echo "$(date '+%F %T') start $s"
    taskpolicy -b caffeinate -i .venv/bin/python scripts/paper_baselines.py --run "runs/$s" --reports-seed 10000 \
        > "results/paper_baselines/$s.log" 2>&1
    echo "$(date '+%F %T') done $s exit $?"
done
echo "$(date '+%F %T') all done"
