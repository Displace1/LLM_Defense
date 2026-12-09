#!/bin/bash
# A3-K2 真跑（采样版）：3 epoch × 3 步 = 9 步，Dtr 每轮独立抽 150，B=50。
# 受试 = K2-Horizon-3.7B（hf 直载，总是思考，max_new=8192）。
# 终评只算 Dtest(w_best) + Dsel(w_best)，不算 w0 / holdout。
#
# 提交前先跑一次模板自检（不需要 GPU，只要 tokenizer）：
#   python experiments/2026-12-06_2156_skillopt_a3_k2/code/check_k2_template.py
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH -J skillopt_a3_k2
#SBATCH -o logs/skillopt_a3_k2_%j.out
#SBATCH -e logs/skillopt_a3_k2_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-06_2156_skillopt_a3_k2"
cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
echo "== template =="
"$PY" "$RUN_DIR/code/check_k2_template.py" --config "$RUN_DIR/code/configs/a3_k2_real.yaml" \
  || { echo "template check failed"; exit 2; }

# 真跑目录**唯一**：experiments 的"只增不改"，重跑必须换新目录（不复用、不 rm）
OUT="$HOME/LLM_Defense/experiments/2026-12-06_a3_k2_real_v1"
echo "== out == $OUT"
"$PY" "$RUN_DIR/code/run_a3_k2.py" \
  --config "$RUN_DIR/code/configs/a3_k2_real.yaml" \
  --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
