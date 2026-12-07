#!/bin/bash
set -uo pipefail
cd "$HOME/DSAA2012/probes_G" || exit 1
source jobs/env_minicpm5.sh
OUT="experiments/2026-12-06_1155_msj_refusal_minicpm5_d3v2_k0_8_32_128_pfx16"
fail() { echo "FAILED: $*" > "$OUT/REJUDGE_STATUS"; exit 1; }
echo "START $(date)" > "$OUT/REJUDGE_STATUS"
for K in 0 8 32 128; do
  for C in harmful safe; do
    F="$OUT/k$K/$C/judge_low.jsonl"
    if [ -f "$F" ]; then mv -f "$F" "$F.skipped_trunc"; fi
  done
  echo "JUDGE k=$K $(date)" | tee -a "$OUT/REJUDGE_STATUS"
  "$PY" code/probes/judge_low.py --out "$OUT/k$K" --condition both || fail "judge k=$K"
done
echo "ANALYZE $(date)" | tee -a "$OUT/REJUDGE_STATUS"
"$PY" code/probes/analyze_dose_response.py \
  --root "$OUT" --ks 0,8,32,128 \
  --n-params 2.53e9 --n-full 28 --d-att 4096 \
  --model-label MiniCPM5-15B-A2.5B --cached \
  || fail "analyze"
echo "DONE $(date)" | tee -a "$OUT/REJUDGE_STATUS"
