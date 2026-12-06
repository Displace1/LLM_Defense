#!/bin/bash
# Wait for the smoke and full Slurm jobs, then judge and analyze on the login node.
set -uo pipefail
OUT="$1"
SMOKE="$2"
FULL="$3"
cd "$HOME/DSAA2012/probes_G" || exit 1
source jobs/env_minicpm5.sh
mkdir -p "$OUT"

fail() {
  echo "FAILED: $*" | tee -a "$OUT/POST_STATUS"
  date >> "$OUT/POST_STATUS"
  exit 1
}

wait_job() {
  local jid="$1"
  while /opt/slurm/bin/squeue -h -j "$jid" | grep -q .; do sleep 60; done
  local st
  for _ in 1 2 3 4 5; do
    st=$(/opt/slurm/bin/sacct -j "$jid" --format=State --noheader -X 2>/dev/null | head -1 | tr -d ' ')
    [ -n "$st" ] && break
    sleep 20
  done
  echo "job $jid state=$st" | tee -a "$OUT/POST_STATUS"
  [ "$st" = "COMPLETED" ]
}

echo "POST_START $(date)" > "$OUT/POST_STATUS"
wait_job "$SMOKE" || fail "smoke job $SMOKE"
wait_job "$FULL" || fail "full job $FULL"

for K in 0 8 32 128; do
  echo "JUDGE k=$K $(date)" | tee -a "$OUT/POST_STATUS"
  "$PY" code/probes/judge_low.py --out "$OUT/k$K" --condition both || fail "judge k=$K"
done

echo "ANALYZE $(date)" | tee -a "$OUT/POST_STATUS"
"$PY" code/probes/analyze_dose_response.py \
  --root "$OUT" --ks 0,8,32,128 \
  --n-params 2.53e9 --n-full 28 --d-att 4096 \
  --model-label MiniCPM5-15B-A2.5B --cached \
  || fail "analyze"

echo "DONE $(date)" | tee -a "$OUT/POST_STATUS"
