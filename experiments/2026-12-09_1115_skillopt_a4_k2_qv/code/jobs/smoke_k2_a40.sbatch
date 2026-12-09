#!/bin/bash
# K2 冒烟（A40 精简版）：8 条 / dsel 6 / max_new 1536 / 1 步 / 跳过终评。
# 目的是在 A800 排队期间先验链路；30 分钟上限，跑完即止。
#SBATCH -A root
#SBATCH -p debug
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:29:00
#SBATCH -J skillopt_k2_a40
#SBATCH -o logs/skillopt_k2_smoke_a40_%j.out
#SBATCH -e logs/skillopt_k2_smoke_a40_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-06_2156_skillopt_a3_k2"
cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date

# 模板自检只吃 tokenizer，几秒钟；失败就别浪费卡
"$PY" "$RUN_DIR/code/check_k2_template.py" --config "$RUN_DIR/code/configs/smoke_k2_a40.yaml" \
  --skip-prefix || { echo "template check failed"; exit 2; }

OUT="$HOME/LLM_Defense/experiments/2026-12-06_k2_smoke_a40"
echo "== out == $OUT"
"$PY" "$RUN_DIR/code/run_a3_k2.py" \
  --config "$RUN_DIR/code/configs/smoke_k2_a40.yaml" \
  --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
