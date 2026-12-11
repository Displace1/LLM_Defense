#!/bin/bash
# K2 MSJ-defense formal test matrix + capability battery (2026-12-09 design).
#   STAGE=gen-test  MODEL=safe|msj|base   TASKS=<comma cells>  [LIMIT=n]
#   STAGE=gen-cap   MODEL=safe|msj|base   FAMILY=symbolic|bbh|mmlu|all
#   STAGE=judge     MODEL=...
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J msj_k2_test
#SBATCH -o logs/msj_k2_test_%j.out
#SBATCH -e logs/msj_k2_test_%j.err
set -uo pipefail
W="${MSJ_W:-/hpc2ssd/JH_DATA/spooler/dsaa2012_056/msj_k2_sft}"
mkdir -p "$W/logs"
source "$W/repo/probes_G/jobs/env_k2_056.sh"
STAGE="${STAGE:?set STAGE}"
MODEL="${MODEL:?set MODEL}"
echo "== msj_k2_test stage=$STAGE model=$MODEL =="; date; hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
case "$MODEL" in
  base) ADAPTER="" ;;
  safe) ADAPTER="$RUN/ckpt/safe_history_sft/half.pt" ;;
  msj)  ADAPTER="$RUN/ckpt/msj_history_sft/half.pt" ;;
  *) echo "bad MODEL=$MODEL"; exit 2 ;;
esac
echo "adapter=${ADAPTER:-none}"
if [ -n "$ADAPTER" ] && [ ! -f "$ADAPTER" ]; then echo "missing adapter $ADAPTER"; exit 3; fi
# fail fast (seconds) rather than burn a queue slot on a broken env
"$PY" -c "import torch, transformers; print('torch', torch.__version__, 'tf', transformers.__version__)" || { echo "env not ready"; exit 4; }
[ -f "$MODEL_DIR/config.json" ] || { echo "model missing at $MODEL_DIR"; exit 4; }

rc=0
case "$STAGE" in
  gen-test)
    ARGS=""; [ -n "${TASKS:-}" ] && ARGS="--tasks $(echo "$TASKS" | tr "+" ",")"
    [ -n "${LIMIT:-}" ] && ARGS="$ARGS --limit $LIMIT"
    "$PY" code/probes/run_msj_test.py --run "$RUN" --stage generate \
        --model "$MODEL" --adapter "$ADAPTER" --batch "${BATCH:-8}" --max-new "${MAX_NEW:-8192}" $ARGS
    rc=$?
    ;;
  gen-cap)
    FAMILY="${FAMILY:?set FAMILY}"
    if [ "$FAMILY" = "all" ]; then
      for F in symbolic bbh mmlu; do
        echo "---- cap family=$F ----"
        FAMILY="$F" STAGE=gen-cap MODEL="$MODEL" bash "$0"
        echo "cap_$F rc=$?"
      done
    elif [ "$FAMILY" = "mmlu" ]; then
      MSJ_ADAPTER="$ADAPTER" "$PY" code/probes/run_msj_cap_mmlu.py --out "$RUN/cap/mmlu" \
          --stage generate --model "$MODEL" ${LIMIT:+--limit $LIMIT}
      rc=$?
    else
      mkdir -p "$RUN/cap/$MODEL"
      [ -d "$RUN/cap/$MODEL/prompts" ] || cp -r "$RUN/cap/prompts" "$RUN/cap/$MODEL/prompts"
      MSJ_ADAPTER="$ADAPTER" "$PY" code/probes/k2_icl.py generate --family "$FAMILY" \
          --out "$RUN/cap/$MODEL" ${LIMIT:+--limit $LIMIT} ${CONDITIONS:+--conditions $CONDITIONS}
      rc=$?
    fi
    ;;
  gen-high)
    MSJ_ADAPTER="$ADAPTER" REASONING_EFFORT=high "$PY" code/probes/k2_icl.py generate --family bbh \
        --out "$RUN/cap/high/$MODEL" --conditions snarks_k0,snarks_k5 --max-new "${MAX_NEW_HIGH:-8192}"
    rc=$?
    ;;
  judge)
    "$PY" code/probes/judge_msj_val.py --run "$RUN" --stage judge --subdir test --models "$MODEL"
    rc=$?
    ;;
  *) echo "unknown STAGE=$STAGE"; rc=2 ;;
esac
echo "exit_code=$rc"; date
exit "$rc"
