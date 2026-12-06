#!/bin/bash
# K2 MSJ k=128, shared prefixes, A800. batch=4 is faster than 8 in pilot.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 08:00:00
#SBATCH -J msj_k2_b
#SBATCH -o logs/msj_k2_b_%j.out
#SBATCH -e logs/msj_k2_b_%j.err
set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_k2.sh"
echo "== K2 B start =="; date; hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" code/probes/run_msj_k2_prefix.py generate --k 128 --condition both \
  --out "$OUT/k128" --prefixes "$PREFIXES" --batch 4
rc=$?; echo "exit_code=$rc"; date
exit "$rc"
