#!/bin/bash
set -uo pipefail
source /hpc2hdd/home/dsaa2012_065/DSAA2012/probes_G/jobs/env_k2.sh
OUT="$PROBE_ROOT/experiments/2026-12-06_1745_k2_icl"
echo "== K2 ICL pilot srun start =="
date
hostname
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true
"$PY" code/probes/k2_icl.py generate --out "$OUT" --family symbolic \
  --pilot --limit-per-condition 2 --batch 4
rc=$?; echo "exit_code_symbolic=$rc"; [ "$rc" -eq 0 ] || exit "$rc"
"$PY" code/probes/k2_icl.py generate --out "$OUT" --family bbh \
  --pilot --limit-per-condition 2 --batch 2
rc=$?; echo "exit_code_bbh=$rc"; [ "$rc" -eq 0 ] || exit "$rc"
"$PY" code/probes/k2_icl.py score --out "$OUT/pilot"
echo "== K2 ICL pilot srun done =="
date
