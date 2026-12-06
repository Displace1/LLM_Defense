#!/bin/bash
# Wait for weights, then submit smoke+benchmark and the dependent full run,
# then launch the login-node judge/analysis waiter.
set -uo pipefail
cd "$HOME/DSAA2012/probes_G" || exit 1
source jobs/env_minicpm5.sh
OUT="experiments/2026-12-06_0035_msj_refusal_minicpm5_k0_8_32_128_pfx16"
mkdir -p "$OUT"

for i in $(seq 1 360); do
  if [ -f "$MODEL_DIR/download_manifest.json" ]; then break; fi
  sleep 60
done
if [ ! -f "$MODEL_DIR/download_manifest.json" ]; then
  echo "FAILED: weights timeout" > "$OUT/POST_STATUS"
  exit 1
fi
"$PY" code/probes/wait_weights.py || {
  echo "FAILED: weights incomplete" > "$OUT/POST_STATUS"
  exit 1
}

SMOKE=$(/opt/slurm/bin/sbatch --parsable -p emergency_gpu -t 01:00:00 \
  --export=ALL,OUT="$OUT" jobs/smoke_bench_minicpm5.sbatch) || {
  echo "FAILED: smoke submit" > "$OUT/POST_STATUS"; exit 1; }
echo "$SMOKE" > "$HOME/mc5_smoke_job.txt"
echo "SMOKE=$SMOKE $(date)" | tee -a "$OUT/POST_STATUS"

FULL=$(/opt/slurm/bin/sbatch --parsable -p i64m1tga800ue -t 08:00:00 \
  --dependency=afterok:$SMOKE --export=ALL,OUT="$OUT" jobs/msj_refusal_minicpm5.sbatch) || {
  echo "FAILED: full submit" > "$OUT/POST_STATUS"; exit 1; }
echo "$FULL" > "$HOME/mc5_full_job.txt"
echo "FULL=$FULL $(date)" | tee -a "$OUT/POST_STATUS"

nohup bash jobs/post_minicpm5.sh "$OUT" "$SMOKE" "$FULL" \
  > "$HOME/post_minicpm5.log" 2>&1 < /dev/null &
echo "POST_PID=$! $(date)" | tee -a "$OUT/POST_STATUS"
