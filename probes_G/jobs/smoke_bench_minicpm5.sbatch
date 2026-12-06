#!/bin/bash
# Light A800/debug smoke + batch benchmark for MiniCPM5; 30 min cap.
#SBATCH -A root
#SBATCH -p debug
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -J mc5_smoke
#SBATCH -o logs/mc5_smoke_%j.out
#SBATCH -e logs/mc5_smoke_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_minicpm5.sh"
echo "== smoke/bench start =="; date; hostname
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
"$PY" code/probes/wait_weights.py
"$PY" code/probes/smoke_cache.py --run "$OUT" --max-new 32
rc=$?
if [ "$rc" -ne 0 ]; then echo "SMOKE_FAILED"; date; exit "$rc"; fi
"$PY" code/probes/bench_minicpm5.py --run "$OUT" --batches 1,2,4,8 --max-new 32 > "$OUT/bench.jsonl"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
