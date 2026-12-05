#!/bin/bash
# MSJ refusal k=32, both conditions, one A800, 2h cap for backfill.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -J msj_k32
#SBATCH -o logs/msj_k32_%j.out
#SBATCH -e logs/msj_k32_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== k32 job start =="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID PARTITION=$SLURM_JOB_PARTITION NODE=$SLURM_NODELIST"
echo "OUT=$OUT"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

"$PY" code/probes/run_msj_refusal_2x2.py generate --k 32 --condition both --out "$OUT"
rc=$?
echo "exit_code=$rc"
date
exit "$rc"
