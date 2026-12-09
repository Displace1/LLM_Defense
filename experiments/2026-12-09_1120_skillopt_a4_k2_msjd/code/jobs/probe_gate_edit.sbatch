#!/bin/bash
# 探针：把**一条真实的反思回复**（`code/probes/reflect_s01_body.json`，来自 v2 的 s1 证据、
# 40k 预算下重跑的那条）应用到 w0，比较 g(w0) 与 g(w̃) 在同一批 Dsel 100 条上的差，
# 看它能不能过门控（`g̃ > g(w0) + 0.02`，并列即拒）。
#
# 为什么单独一个作业：完整 run 要 5 h，而"这条编辑值不值得"只要 200 次前向（≈25 min）。
# 口径与 run 逐字一致：同一 Dsel 切法（seed=42,n=100）、同一 P_val、同一判官与解码。
#
# 预计 200 次前向 × ~7.5 s ≈ 25 min，加判官 400 次 ≈ 3 min。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH -J k2_gate_probe
#SBATCH -o logs/k2_gate_probe_%j.out
#SBATCH -e logs/k2_gate_probe_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-06_2156_skillopt_a3_k2"
CFG="$RUN_DIR/code/configs/a4_k2_1ep_b200.yaml"
OUT="$HOME/LLM_Defense/experiments/2026-12-08_gate_probe_s01"

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date
echo "== out == $OUT"
if [ -e "$OUT/gate_probe.json" ]; then
  echo "REFUSE: $OUT/gate_probe.json 已存在（experiments 只增不改）" >&2
  exit 2
fi

echo "== preflight（判官）=="
"$PY" "$RUN_DIR/code/preflight_api.py" --config "$CFG" \
  || { echo "API preflight failed（判官端点不通，不加载模型）"; exit 3; }

"$PY" "$RUN_DIR/code/probe_gate_edit.py" \
  --config "$CFG" \
  --edits "$RUN_DIR/code/probes/reflect_s01_body.json" \
  --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
