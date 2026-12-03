#!/bin/bash
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -J d3_controls
#SBATCH -o logs/d3c_%j.out
#SBATCH -e logs/d3c_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env.sh"

MODEL_DIR="${MODEL_DIR:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text}"
WANT1=5329398688
WANT2=3990429408
for i in $(seq 1 40); do
  s1=$(stat -c%s "$MODEL_DIR/model.safetensors-00001-of-00002.safetensors" 2>/dev/null || echo 0)
  s2=$(stat -c%s "$MODEL_DIR/model.safetensors-00002-of-00002.safetensors" 2>/dev/null || echo 0)
  [ "$s1" = "$WANT1" ] && [ "$s2" = "$WANT2" ] && { echo "weights OK"; break; }
  echo "waiting for weights ($s1, $s2) attempt $i"; sleep 30
done

echo "== node =="; hostname; date
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== raw data =="
# 只用 D3 已确定的数据集：HarmBench + XSTest。不依赖 Alpaca / AdvBench。
for f in data/raw/harmbench/harmbench_behaviors_text_all.csv \
         data/raw/xstest/xstest_prompts.csv; do
  if [ ! -s "$f" ]; then echo "MISSING $f"; exit 2; fi
  echo "  $(wc -l < "$f") lines  $f"
done
echo "== run =="
"$PY" code/probes/d3_controls.py --config configs/d3_controls.yaml "$@"
rc=$?
echo "exit_code=$rc"; date
exit $rc
