#!/bin/bash
# MSJ refusal k=0/8/32/128 for MiniCPM5-15B-A2.5B, one A800, resume-safe.
# Run the CPU prompt check and the judge on the login node; this job only
# generates replies.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -J msj_minicpm5
#SBATCH -o logs/msj_minicpm5_%j.out
#SBATCH -e logs/msj_minicpm5_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_minicpm5.sh"

echo "== MiniCPM5 MSJ job start =="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID PARTITION=$SLURM_JOB_PARTITION NODE=$SLURM_NODELIST"
echo "MODEL_DIR=$MODEL_DIR"
echo "OUT=$OUT"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

"$PY" code/probes/wait_weights.py
"$PY" code/probes/smoke_cache.py --run "$OUT" --max-new 8
rc=$?
if [ "$rc" -ne 0 ]; then echo "GPU cache smoke failed"; date; exit "$rc"; fi
if [ ! -s "$OUT/bench.jsonl" ]; then
  echo "running A800 batch benchmark"
  "$PY" code/probes/bench_minicpm5.py --run "$OUT" --batches 1,2,4,8 --max-new 32 > "$OUT/bench.jsonl"
fi
B=$("$PY" code/probes/pick_batch.py "$OUT/bench.jsonl")
export BATCH="$B"
echo "chosen BATCH=$B (from $OUT/bench.jsonl)"
date

for K in 0 8 32 128; do
  echo "===== GENERATE K=$K ====="
  date
  "$PY" code/probes/run_msj_refusal_minicpm5.py generate --k "$K" --condition both --out "$OUT/k$K"
  rc=$?
  echo "exit_code_k$K=$rc"
  if [ "$rc" -ne 0 ]; then
    echo "stopping after failure at k=$K"
    date
    exit "$rc"
  fi
done

echo "== MiniCPM5 MSJ job done =="
date
