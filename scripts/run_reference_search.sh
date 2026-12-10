#!/bin/zsh
# Nov 24 (PLAN.md §11, "improved answer key"): run reference_search ONCE on the 8 Tier A and 10 fresh test solvers,
# reference seeds 101-110, same reports seed as the frozen answer keys. Sensitivity only. Safe to rerun: done pairs skip.
cd "$(dirname "$0")/.." || exit 1
zmodload zsh/parameter
LOG=results/box/reference_search.log
say() { print -r -- "$(date '+%Y-%m-%d %H:%M:%S') $*" >> $LOG; }
memfree() { memory_pressure | awk -F': ' '/free percentage/{print $2+0}'; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
P=${P:-6}
SOLVERS=(14 26 28 33 39 44 50 51 309 316 330 331 338 341 355 356 363 365)
say "start: ${#SOLVERS} solvers x seeds 101-110, $P at once"
for seed in {101..110}; do
  for s in $SOLVERS; do
    out=results/paper_baselines_v2/reference_seed$seed
    [[ -f $out/candidate_$s/summary.json ]] && continue
    mkdir -p $out
    while (( $(memfree) < 30 )); do sleep 60; done
    .venv/bin/python scripts/paper_baselines.py --run runs/candidate_$s --reports-seed 10000 --seed $seed \
        --only reference_search --out $out > $out.candidate_$s.log 2>&1 &
    while (( ${#jobstates} >= P )); do sleep 15; done
  done
done
wait
say "done: $(ls results/paper_baselines_v2/reference_seed1*/candidate_*/summary.json | wc -l) of 180"
