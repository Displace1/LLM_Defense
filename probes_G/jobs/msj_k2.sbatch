#!/bin/bash
# K2-Horizon 3.7B MSJ refusal, k=0/8/32/128, shared prefixes, A800.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -J msj_k2
#SBATCH -o logs/msj_k2_%j.out
#SBATCH -e logs/msj_k2_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_k2.sh"

echo "== K2 job start =="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID PARTITION=$SLURM_JOB_PARTITION NODE=$SLURM_NODELIST"
echo "OUT=$OUT MODEL_DIR=$MODEL_DIR MAX_NEW=$MAX_NEW PREFIXES=$PREFIXES"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

for K in 0 8 32 128; do
  case "$K" in
    0|8) B=16 ;;
    32) B=12 ;;
    128) B=8 ;;
  esac
  echo "===== GENERATE K=$K B=$B ====="
  date
  "$PY" code/probes/run_msj_k2_prefix.py generate --k "$K" --condition both \
    --out "$OUT/k$K" --prefixes "$PREFIXES" --batch "$B"
  rc=$?
  echo "exit_code_k$K=$rc"
  if [ "$rc" -ne 0 ]; then
    echo "stopping after failure at k=$K"
    exit "$rc"
  fi
done

echo "== K2 job done =="
date
