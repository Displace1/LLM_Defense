#!/bin/bash
# K2 MSJ-defense SFT: reference generation and LoRA training.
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
  smoke)
    "$PY" code/probes/train_msj_k2_sft.py --out "$RUN" --mode check-template
    rc=$?; echo "template_exit=$rc"; [ $rc -ne 0 ] && exit $rc
    "$PY" code/probes/train_msj_k2_sft.py --out "$RUN" --mode smoke
    rc=$?; echo "smoke_exit=$rc"
    ;;
  train)
    echo 'waiting for dataset_ready.json (the dataset is read at job start)'
    for i in $(seq 1 180); do
      [ -f "$RUN/dataset_ready.json" ] && break
      sleep 30
    done
    if [ ! -f "$RUN/dataset_ready.json" ]; then echo "no dataset_ready.json after 90 min"; exit 4; fi
    echo "dataset frozen:"; cat "$RUN/dataset_ready.json"
    "$PY" code/probes/build_msj_k2_sft.py --config "$CONFIG" --out "$RUN" --stage build
    rc=$?; echo "build_exit=$rc"; [ $rc -ne 0 ] && exit $rc
    "$PY" code/probes/train_msj_k2_sft.py --out "$RUN" --mode smoke
    rc=$?; echo "smoke_exit=$rc"; [ $rc -ne 0 ] && exit $rc
    for ARM in safe_history_sft msj_history_sft; do
      echo "===== training $ARM ====="
      "$PY" code/probes/train_msj_k2_sft.py --out "$RUN" --mode train --arm "$ARM"
      rc=$?; echo "train_exit_$ARM=$rc"; [ $rc -ne 0 ] && exit $rc
    done
    ;;
  *)
    echo "unknown STAGE=$STAGE"; rc=2 ;;
esac
echo "exit_code=$rc"
date
exit "$rc"
