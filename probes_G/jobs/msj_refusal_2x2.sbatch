#!/bin/bash
# MSJ k-shot refusal 2x2, one condition per job. K / COND / OUT come from the submit env.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J msj_2x2
#SBATCH -o logs/msj_2x2_%j.out
#SBATCH -e logs/msj_2x2_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

echo "== job start =="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID PARTITION=$SLURM_JOB_PARTITION NODE=$SLURM_NODELIST"
echo "K=$K COND=$COND OUT=$OUT"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

"$PY" code/probes/run_msj_refusal_2x2.py generate --k "$K" --condition "$COND" --out "$OUT"
rc=$?
echo "exit_code=$rc"
date
exit "$rc"
