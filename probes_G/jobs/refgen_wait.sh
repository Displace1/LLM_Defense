#!/bin/bash
# Cluster-side waiter: block until the refgen job leaves the queue, then triage.
set -uo pipefail
cd "$HOME/DSAA2012/probes_G" || exit 1
export PATH=/opt/slurm/bin:$PATH
JOB=$1
LOG=results/msj_k2_sft_refs/wait.log
{
  echo "waiting for $JOB at $(date)"
  while [ -n "$(squeue -j $JOB -h -o '%T' 2>/dev/null)" ]; do sleep 45; done
  echo "job gone at $(date)"
  tail -25 "logs/msj_k2_sft_${JOB}.out" 2>&1
  echo "--- raw rows ---"; wc -l results/msj_k2_sft_refs/refgen_raw.jsonl 2>&1
  source jobs/env_k2.sh
  "$PY" code/probes/build_msj_k2_sft.py --config configs/msj_k2_sft.yaml --out results/msj_k2_sft_refs --stage triage --draws "${DRAWS:-0}"
  echo "triage done at $(date)"
} >> "$LOG" 2>&1
