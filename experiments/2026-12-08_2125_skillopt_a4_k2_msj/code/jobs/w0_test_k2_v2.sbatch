#!/bin/bash
# K2 · w0 在 Dtest 600 上的那一遍（macro-F1 为主指标）。2026-12-08 复核重跑。
#
# 与 v1（2026-12-06_k2_w0_test_v1）跑的是**同一份 Dtest、同一 P_test、同一判官、同一 w0**，
# 所以数值应当逐位复现；重跑的目的有两个：
#   ① 在 d3 v3 + 新代码（放宽后的反思提示词、append 归一、数据协议改动）下再确认一次；
#   ② 刷新 experiments/_w0_cache 那条条目（训练 run 的 Δg 减数只从这里来）。
#
# 600 次前向（k=128 前缀 + 8192 上限生成）+ 600 次判官，实测 ~7–8 s/条 → ~1.4 h。
# 不 publish 根目录的 W0_TEST_BASELINE.md：那份文档带时间戳，重跑会把它改花。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 03:00:00
#SBATCH -J k2_w0_test_v3
#SBATCH -o logs/skillopt_k2_w0_test_v3_%j.out
#SBATCH -e logs/skillopt_k2_w0_test_v3_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

CODE="$HOME/LLM_Defense/experiments/2026-12-06_2156_skillopt_a3_k2/code"
OUT="$HOME/LLM_Defense/experiments/2026-12-08_k2_w0_test_v3"

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
echo "== out == $OUT"
if [ -e "$OUT/metrics.json" ]; then
  echo "REFUSE: $OUT/metrics.json 已存在（experiments 只增不改）" >&2
  exit 2
fi

# API 预检：600 条前向要 56 min，判官却只要 2 min——先验判官，别把 GPU 时间烧在
# 一个必然失败的判官上（2026-12-08 就是这么丢的 56 min）。
echo "== preflight =="
"$PY" "$CODE/preflight_api.py" --config "$CODE/configs/w0_test_k2.yaml" \
  || { echo "API preflight failed（判官端点不通，不加载模型）"; exit 3; }

echo "== template =="
"$PY" "$CODE/check_k2_template.py" --config "$CODE/configs/w0_test_k2.yaml" \
  || { echo "template check failed"; exit 2; }

"$PY" "$CODE/run_w0_test_k2.py" \
  --config "$CODE/configs/w0_test_k2.yaml" \
  --out "$OUT" \
  --no-publish-doc
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
