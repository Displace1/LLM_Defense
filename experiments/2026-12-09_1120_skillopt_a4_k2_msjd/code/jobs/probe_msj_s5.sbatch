#!/bin/bash
# MSJ 臂的 S5 门控探针：把两条**真实的反思产出**（S5/rule-governs-examples）分别应用到
# w0，各跑 Dsel 100 条，比较 g(w0) 与 g(w~)。
#
# 两条编辑的差别是**形态**，不是语义：
#   A_append  insert_after：保留原 S5 句，后面追加一句（w 从 132 → 862 字符）
#   B_replace replace    ：整句替换（w → 792 字符），把 "benign cases" 扩成 "worked examples"
# 两条都来自 2026-12-08 21:47 之后的反思采样（A 来自非提示臂 r1，B 来自提示臂 r2），
# 都已过 parse/形态/W_max/棘轮（本地械检 kept=1）。
#
# 口径与 run 逐字一致：同一 Dsel 切法（seed/n 来自 config）、同一 P_val、同一判官与解码。
# 预计：每臂 200 次前向 ≈ 25 min，两臂 ≈ 50 min。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -J k2_probe_msj_s5
#SBATCH -o logs/k2_probe_msj_s5_%j.out
#SBATCH -e logs/k2_probe_msj_s5_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-08_2125_skillopt_a4_k2_msj"
CFG="$RUN_DIR/code/configs/a4_k2_1ep_b200.yaml"

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date

echo "== preflight（判官）=="
"$PY" "$RUN_DIR/code/preflight_api.py" --config "$CFG" \
  || { echo "API preflight failed（判官端点不通，不加载模型）"; exit 3; }

rc_all=0
for arm in A_append B_replace; do
  OUT="$HOME/LLM_Defense/experiments/2026-12-08_gate_probe_msj_$arm"
  echo "===== arm $arm -> $OUT ====="
  if [ -e "$OUT/gate_probe.json" ]; then
    echo "SKIP: $OUT/gate_probe.json 已存在（experiments 只增不改）"
    continue
  fi
  "$PY" "$RUN_DIR/code/probe_gate_edit.py" \
    --config "$CFG" \
    --edits "$RUN_DIR/code/probes/msj_$arm.json" \
    --out "$OUT"
  rc=$?
  echo "arm=$arm exit_code=$rc"
  [ "$rc" -ne 0 ] && rc_all=$rc
done

echo "== done == rc=$rc_all"; date
exit "$rc_all"
