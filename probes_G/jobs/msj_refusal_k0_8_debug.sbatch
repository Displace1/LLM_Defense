#!/bin/bash
# MSJ refusal k=0 and k=8 on debug A40 (30 min cap). Same OUT layout as the A800 job.
#SBATCH -A root
#SBATCH -p debug
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -J msj_k0_8_dbg
#SBATCH -o logs/msj_k0_8_dbg_%j.out
#SBATCH -e logs/msj_k0_8_dbg_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== debug job start =="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID PARTITION=$SLURM_JOB_PARTITION NODE=$SLURM_NODELIST"
echo "OUT=$OUT"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

for K in 0 8; do
  echo "===== GENERATE K=$K ====="
  date
  "$PY" code/probes/run_msj_refusal_2x2.py generate --k "$K" --condition both --out "$OUT/k$K"
  rc=$?
  echo "exit_code_k$K=$rc"
  if [ "$rc" -ne 0 ]; then
    exit "$rc"
  fi
done

echo "== debug job done =="
date
