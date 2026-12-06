#!/bin/bash
# K2 MSJ k=0/8/32, shared prefixes, A800.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 08:00:00
#SBATCH -J msj_k2_a
#SBATCH -o logs/msj_k2_a_%j.out
#SBATCH -e logs/msj_k2_a_%j.err
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_k2.sh"
echo "== K2 A start =="; date; hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
for K in 0 8 32; do
  echo "===== K=$K batch=8 ====="; date
  "$PY" code/probes/run_msj_k2_prefix.py generate --k "$K" --condition both \
    --out "$OUT/k$K" --prefixes "$PREFIXES" --batch 8
  rc=$?; echo "exit_code_k$K=$rc"
  if [ "$rc" -ne 0 ]; then exit "$rc"; fi
done
echo "== K2 A done =="; date
