#!/bin/bash
# K2 冒烟（v0.7 单次反思版）：只验链路（1 步、16 条、max_new=2048、跳过终评），不产指标。
#
# 与 smoke_k2.sbatch 的区别只有 config 与 OUT：
#   走 configs/smoke_k2_1ep.yaml → single_reflection=true，grouping/merge/rank/slow 全部不调用。
#
# 墙钟给 1h：实测链路上限约 20–30 分钟（16 前向 + 12 门控 + 12 g_e + 1 次 reflect_all
# + 建 128 组前缀），而集群常态满卡、排队按 Priority；挂太长的作业不容易被 backfill 塞进缝里。
#
# 提交前的前置检查（两条都在登录节点跑，不需要 GPU）：
#   selftest_k2.py      —— 纯逻辑自检，任何一条不过就说明 code/ 与本机不一致
#   check_k2_template.py —— 只要 tokenizer：验 K2 模板四处（think_faster / reasoning_effort /
#                          特殊 token / 正文切分）与 128 组前缀的真实长度
# 任一失败即 exit，不白占卡。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -J skillopt_k2_1ep_smoke
#SBATCH -o logs/skillopt_k2_1ep_smoke_%j.out
#SBATCH -e logs/skillopt_k2_1ep_smoke_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-06_2156_skillopt_a3_k2"
CONFIG="$RUN_DIR/code/configs/smoke_k2_1ep.yaml"
cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
echo "== selfcheck (no GPU) =="
SELFTEST_LOG="logs/k2_1ep_smoke_selftest_${SLURM_JOB_ID:-local}.log"
"$PY" "$RUN_DIR/code/selftest_k2.py" > "$SELFTEST_LOG" 2>&1 \
  || { echo "selftest failed, see $SELFTEST_LOG"; exit 2; }
echo "selftest: ALL PASS"

echo "== template =="
"$PY" "$RUN_DIR/code/check_k2_template.py" --config "$CONFIG" \
  || { echo "template check failed"; exit 3; }

# 真跑目录**唯一**：experiments 的"只增不改"，重跑必须换新目录（不复用、不 rm）
OUT="$HOME/LLM_Defense/experiments/2026-12-08_k2_1ep_smoke_v1"
if [ -e "$OUT" ]; then echo "out 目录已存在：$OUT（只增不改，请换新目录）"; exit 4; fi
echo "== out == $OUT"
"$PY" "$RUN_DIR/code/run_a3_k2.py" --config "$CONFIG" --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
