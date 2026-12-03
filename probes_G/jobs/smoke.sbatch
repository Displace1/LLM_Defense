#!/bin/bash
#SBATCH -A root
#SBATCH -p i64m1tga40u
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -J g_smoke
#SBATCH -o logs/smoke_%j.out
#SBATCH -e logs/smoke_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

MODEL_DIR="${MODEL_DIR:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text}"
MODE="${MODE:-both}"

# 权重可能还在下载；排队排到时通常已就绪，这里再兜一层
WANT1=5329398688
WANT2=3990429408
for i in $(seq 1 60); do
  s1=$(stat -c%s "$MODEL_DIR/model.safetensors-00001-of-00002.safetensors" 2>/dev/null || echo 0)
  s2=$(stat -c%s "$MODEL_DIR/model.safetensors-00002-of-00002.safetensors" 2>/dev/null || echo 0)
  if [ "$s1" = "$WANT1" ] && [ "$s2" = "$WANT2" ]; then
    echo "weights complete: $s1 + $s2 bytes"
    break
  fi
  echo "waiting for weights ($s1/$WANT1, $s2/$WANT2) attempt $i"
  sleep 30
done

echo "== node =="; hostname
echo "== gpu =="; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== model dir =="; ls -l "$MODEL_DIR" | tail -8
echo "== run mode=$MODE =="
"$PY" code/smoke_model.py --model "$MODEL_DIR" --mode "$MODE"
rc=$?
echo "exit_code=$rc"
exit $rc
