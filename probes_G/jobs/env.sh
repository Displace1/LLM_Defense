#!/bin/bash
# 全局环境。所有 sbatch 脚本 source 本文件，避免参数散落。
# 用法：source "$SLURM_SUBMIT_DIR/jobs/env.sh"
# 外部可用 MODEL_ID=... sbatch 覆盖（env.sh 里用 :- 提供默认值）

export PROBE_ROOT="${PROBE_ROOT:-$HOME/DSAA2012/probes_G}"

# 权重与数据缓存（沿用本账户既有 HF 目录，勿改）
export HF_HOME="${HF_HOME:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # 计算节点无外网；避免联网重试拖慢启动
export TOKENIZERS_PARALLELISM=false

export MODEL_ID="${MODEL_ID:-Qwen/Qwen3.5-4B}"
export MODEL_DIR="${MODEL_DIR:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text}"
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"

cd "$PROBE_ROOT" || exit 1
