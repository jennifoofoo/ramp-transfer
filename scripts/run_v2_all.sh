#!/bin/sh
# Run all v2 jobs locally, 3 in parallel; finished jobs are skipped on restart.
cd "$(dirname "$0")/.."
mkdir -p results/v2/logs
printf '%s\n' synth:0.9 synth:0.0 synth:-0.6 concrete:cement_only concrete:slag concrete:fly_ash concrete:slag_fly_ash synth:0.6 synth:0.3 |
  xargs -P 3 -I{} sh -c 'n=$(echo {} | tr ":" "_"); OMP_NUM_THREADS=2 uv run python -W ignore scripts/run_v2.py --job {} > results/v2/logs/$n.txt 2>&1'
uv run python -W ignore scripts/run_v2.py --report > results/v2/report.txt 2>&1
echo ALL_DONE >> results/v2/report.txt
