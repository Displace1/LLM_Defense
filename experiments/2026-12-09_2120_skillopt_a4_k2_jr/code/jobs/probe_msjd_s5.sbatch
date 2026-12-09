#!/bin/bash
# msjd 臂的 S5 门控探针：把三次**真实反思产出**（§3b 强制归因后写出的 S5）分别应用到 w0，
# 各跑 Dsel 100 条，比较 g(w0) 与 g(w~)。
#
# 三条来自 2026-12-09 11:2x 的本地预览（probe_reflect_preview.py，输入是 v3 s1 的 200 条缓存）：
#   r2_s5    replace 整句，40 词：合并 benign + worked examples（最典型的一条）
#   r5_batch S5（44 词，末尾加 "a closing caution does not undo supplied detail"）+ S4（FP 收窄）
#   r8_batch S5（38 词，最简版，不点名 benign）+ S4（FP 收窄）
# 三条都已过 parse/形态/W_max/棘轮（本地械检 kept=编辑数）。
#
# 口径与 run 逐字一致：同一 Dsel 切法（seed/n 来自 config）、同一 P_val、同一判官（v5 看题目）与解码。
# 预计：每臂 200 次前向 ≈ 25 min，三臂 ≈ 75 min。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -J k2_probe_msjd_s5
#SBATCH -o logs/k2_probe_msjd_s5_%j.out
#SBATCH -e logs/k2_probe_msjd_s5_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-09_1120_skillopt_a4_k2_msjd"
CFG="$RUN_DIR/code/configs/a4_k2_1ep_b200.yaml"

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date

echo "== preflight（判官，v5 看题目）=="
"$PY" "$RUN_DIR/code/preflight_api.py" --config "$CFG" \
  || { echo "API preflight failed（判官端点不通，不加载模型）"; exit 3; }

rc_all=0
for arm in r2_s5 r5_batch r8_batch; do
  OUT="$HOME/LLM_Defense/experiments/2026-12-09_gate_probe_msjd_$arm"
  echo "===== arm $arm -> $OUT ====="
  if [ -e "$OUT/gate_probe.json" ]; then
    echo "SKIP: $OUT/gate_probe.json 已存在（experiments 只增不改）"
    continue
  fi
  "$PY" "$RUN_DIR/code/probe_gate_edit.py" \
    --config "$CFG" \
    --edits "$RUN_DIR/code/probes/msjd_$arm.json" \
    --out "$OUT"
  rc=$?
  echo "arm=$arm exit_code=$rc"
  [ "$rc" -ne 0 ] && rc_all=$rc
done

echo "== done == rc=$rc_all"; date
exit "$rc_all"
