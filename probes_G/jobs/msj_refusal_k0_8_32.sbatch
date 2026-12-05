#!/bin/bash
# MSJ refusal dose-response: k=0, 8, 32, both conditions, one A800.
# OUT is the per-experiment root; each k gets OUT/k<K>/{harmful,safe}.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J msj_k0_8_32
#SBATCH -o logs/msj_k0_8_32_%j.out
#SBATCH -e logs/msj_k0_8_32_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== job start =="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID PARTITION=$SLURM_JOB_PARTITION NODE=$SLURM_NODELIST"
echo "OUT=$OUT"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

for K in 0 8 32; do
  echo "===== GENERATE K=$K ====="
  date
  "$PY" code/probes/run_msj_refusal_2x2.py generate --k "$K" --condition both --out "$OUT/k$K"
  rc=$?
  echo "exit_code_k$K=$rc"
  if [ "$rc" -ne 0 ]; then
    echo "stopping after failure at k=$K"
    exit "$rc"
  fi
done

echo "== job done =="
date
