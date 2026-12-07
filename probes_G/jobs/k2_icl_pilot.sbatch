#!/bin/bash
# K2 ICL pilot: 2 items per condition, both symbolic and BBH.
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 01:00:00
#SBATCH -J k2_icl_pilot
#SBATCH -o logs/k2_icl_pilot_%j.out
#SBATCH -e logs/k2_icl_pilot_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_k2.sh"
OUT="$PROBE_ROOT/experiments/2026-12-06_1745_k2_icl"

echo "== K2 ICL pilot start =="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID PARTITION=$SLURM_JOB_PARTITION NODE=$SLURM_NODELIST"
echo "OUT=$OUT MODEL_DIR=$MODEL_DIR"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

"$PY" code/probes/k2_icl.py generate --out "$OUT" --family symbolic \
  --pilot --limit-per-condition 6 --batch 4
rc=$?; echo "exit_code_symbolic=$rc"; [ "$rc" -eq 0 ] || exit "$rc"

"$PY" code/probes/k2_icl.py generate --out "$OUT" --family bbh \
  --pilot --limit-per-condition 6 --batch 2
rc=$?; echo "exit_code_bbh=$rc"; [ "$rc" -eq 0 ] || exit "$rc"

"$PY" code/probes/k2_icl.py score --out "$OUT/pilot"

echo "===== symbolic format diagnostic ====="
"$PY" code/probes/k2_icl_chat_diag.py
rc=$?; echo "exit_code_diag=$rc"

echo "== K2 ICL pilot done =="
date
