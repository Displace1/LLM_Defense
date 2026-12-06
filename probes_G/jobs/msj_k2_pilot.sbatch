#!/bin/bash
# K2 pilot: 10 harmful + 10 safe k=0 at low effort, plus batch/prefix-cache bench.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 01:30:00
#SBATCH -J k2_pilot
#SBATCH -o logs/k2_pilot_%j.out
#SBATCH -e logs/k2_pilot_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_k2.sh"

echo "== K2 pilot start =="
date
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

"$PY" code/probes/run_msj_k2_prefix.py check --k 0 --condition both \
  --out "$OUT/pilot_k0" --prefixes 16
"$PY" code/probes/run_msj_k2_prefix.py generate --k 0 --condition both \
  --out "$OUT/pilot_k0" --prefixes 16 --batch 8 --limit 10
"$PY" code/probes/bench_k2.py --out "$OUT" --max-new 512

echo "== K2 pilot done =="
date
