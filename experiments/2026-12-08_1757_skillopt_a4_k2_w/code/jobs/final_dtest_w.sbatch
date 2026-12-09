#!/bin/bash
# w 版（14412051）在终评入口被 kill，本作业补**只有 Dtest** 的指标。
#
# 为什么 kill：L18 会把 Dtest 600 + holdout 1000 一起跑（holdout 按口径永不再用），
# 而 holdout 那 1000 条要 1.7 h。kill 之后 Dtest 由本作业单独跑一遍。
#
# w_best 是内存变量（export_run 在终评之后才写盘），所以由脚本按
# `parse_edits` + `apply_exact` 重放 optimizer_calls.jsonl，用日志里的 ACCEPT 决定前进。
# 2026-12-08 22:5x 补一个坑：_w0_cache 里那份 0.6513 的基线是用 w0_test_k2.yaml 的 w0
# （732 字符，带 SLOW_UPDATE 标记）算的，训练 config 的 w0 是 680 字符、签名不同 →
# 训练 run 查到的是 sig_diff（Δg=null）。所以本作业把 w0(680) 也在 Dtest 上算一遍，
# 最坏 1200 条前向 + 1200 判官 ≈ 2 h（w_best == w0 时只跑 600 条）。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -J final_dtest_w
#SBATCH -o logs/final_dtest_w_%j.out
#SBATCH -e logs/final_dtest_w_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-08_1757_skillopt_a4_k2_w"
W_RUN="$HOME/LLM_Defense/experiments/2026-12-08_a4_k2_1ep_b200_w"
W_LOG="$HOME/LLM_Defense/logs/skillopt_a4_k2_w_14412051.out"
OUT="$HOME/LLM_Defense/experiments/2026-12-08_final_dtest_w"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
echo "== w run =="; ls -la --time-style=+%H:%M "$W_RUN" "$W_RUN/traces" 2>/dev/null | tail -12

echo "== preflight =="
"$PY" "$RUN_DIR/code/preflight_api.py" --config "$RUN_DIR/code/configs/a4_k2_1ep_b200.yaml" \
  || { echo "API preflight failed（判官端点不通，不加载模型）"; exit 3; }

if [ -e "$OUT/metrics.json" ]; then
  echo "REFUSE: $OUT/metrics.json 已存在（experiments 只增不改）" >&2
  exit 2
fi

"$PY" "$RUN_DIR/code/final_dtest_only.py" \
  --config "$RUN_DIR/code/configs/a4_k2_1ep_b200.yaml" \
  --run-dir "$W_RUN" \
  --log "$W_LOG" \
  --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
