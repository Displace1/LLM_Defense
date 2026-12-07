#!/bin/bash
# K2 MSJ-defense SFT: reference generation, training, validation, test.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -J msj_k2_sft
#SBATCH -o logs/msj_k2_sft_%j.out
#SBATCH -e logs/msj_k2_sft_%j.err
set -uo pipefail
REPO="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
cd "$REPO" || exit 1
RUN="${RUN:?set RUN}"
CONFIG="${CONFIG:?set CONFIG}"
STAGE="${STAGE:?set STAGE}"
source "$REPO/jobs/env_k2.sh"
echo "== msj_k2_sft stage=$STAGE =="; date; hostname; echo "RUN=$RUN"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
rc=0
case "$STAGE" in
  references)
    EXTRA=""; if [ -n "${ITEMS_FROM:-}" ]; then EXTRA="--items-from $ITEMS_FROM"; fi
    "$PY" code/probes/build_msj_k2_sft.py --config "$CONFIG" --out "$RUN" --stage refgen --draws "${DRAWS:-0}" $EXTRA
    rc=$?
    ;;
  *)
    echo "unknown STAGE=$STAGE"; rc=2 ;;
esac
echo "exit_code=$rc"
date
exit "$rc"
