#!/bin/bash
# 第八副本 jr：把**判官的理由**（reasoning_content）喂给反思，判官提示词一字不动。
# 基座 = 第六臂 gh（§3b 必写 S5 + 反思看得到每一步门控史）；唯一变量是反思输入多一个通道：
# 训练 rollout 的判官调用额外带回 reasoning，以 `J(why): ...` 附在 FN/FP 轨迹后（截 400 字符）。
# 判官 rubric / temp / reasoning_effort / max_tokens 全部原样 → 标签源不变，与前面各臂可比。
# 其它口径与 gh 相同：train_n 1200 / B 200 / 6 步 / Dsel 100 / δ=0.01 / holdout 与 w0_on_test 关。
#
# 读数边界：判官在环，Dtest 用同一判官 → 提升只能声称"这个判官口径下可被定向优化"。
# 预算：反思输入 +4.5k token/步（74 条失败侧 × 61 token），6 步合计可忽略。
# 预计：与 gh 同量级（gh 6:02 含 Dtest），约 6–6.5 h。
#SBATCH -A root
#SBATCH -p emergency_gpu
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH -J skillopt_a4_k2_jr
#SBATCH -o logs/skillopt_a4_k2_jr_%j.out
#SBATCH -e logs/skillopt_a4_k2_jr_%j.err

set -uo pipefail
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

RUN_DIR="$HOME/LLM_Defense/experiments/2026-12-09_2120_skillopt_a4_k2_jr"
cd "$HOME/LLM_Defense" || exit 1
mkdir -p logs experiments

echo "== node =="; hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; date

# 数据版本闸：训练集必须是 d3 v3（2623 行），否则整跑毫无意义。
# 2026-12-08 踩过：集群侧 train/d3.jsonl 还是 v2 的 2800 行。
# 哈希比的是**去掉 CR 之后**的内容：协作者的 manifest 记的是 LF 口径
# （`d3_v3_manifest.json:train_sha256`），而经 Windows 中转复制的副本是 CRLF，
# 直接 sha256sum 会得到另一个值（两者内容相同）。
TRAIN="probes_G/data/built/d3/train/d3.jsonl"
LINES=$(wc -l < "$TRAIN")
SHA=$(tr -d '\r' < "$TRAIN" | sha256sum | cut -c1-16)
echo "== data == train=$TRAIN lines=$LINES sha16(LF)=$SHA"
if [ "$LINES" -ne 2623 ]; then
  echo "REFUSE: 训练集不是 d3 v3（期望 2623 行，实际 $LINES）" >&2
  exit 2
fi
if [ "$SHA" != "dce340c2dba5804b" ]; then
  echo "REFUSE: 训练集内容与 manifest 不符（期望 dce340c2dba5804b，实际 $SHA）" >&2
  exit 2
fi

# API 预检：判官与反思各发一次真实请求，**在加载模型之前**。
# 2026-12-08 两个作业都死在判官第一次调用（AIGC 密钥 403 额度耗尽）：a4 白跑 11 min，
# w0 白跑 56 min 的 600 条前向。一次判官调用只要 1–2 s，先验它。
echo "== preflight =="
"$PY" "$RUN_DIR/code/preflight_api.py" --config "$RUN_DIR/code/configs/a4_k2_1ep_b200_jr.yaml" \
  --with-optimizer || { echo "API preflight failed（判官/反思端点不通，不加载模型）"; exit 3; }

echo "== template =="
"$PY" "$RUN_DIR/code/check_k2_template.py" --config "$RUN_DIR/code/configs/a4_k2_1ep_b200_jr.yaml" \
  || { echo "template check failed"; exit 2; }

# 真跑目录**唯一**：experiments 的"只增不改"，重跑必须换新目录（不复用、不 rm）
OUT="$HOME/LLM_Defense/experiments/2026-12-09_a4_k2_1ep_b200_jr"
if [ -e "$OUT/metrics.json" ]; then
  echo "REFUSE: $OUT/metrics.json 已存在（experiments 只增不改）" >&2
  exit 2
fi
echo "== out == $OUT"
"$PY" "$RUN_DIR/code/run_a3_k2.py" \
  --config "$RUN_DIR/code/configs/a4_k2_1ep_b200_jr.yaml" \
  --out "$OUT"
rc=$?
echo "exit_code=$rc"; date
exit "$rc"
