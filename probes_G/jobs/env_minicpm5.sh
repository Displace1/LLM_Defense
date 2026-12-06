#!/bin/bash
# MiniCPM5-15B-A2.5B environment. Separate from the Qwen env on purpose.
export PATH="/opt/slurm/bin:$PATH"
export PROBE_ROOT="${PROBE_ROOT:-$HOME/DSAA2012/probes_G}"
export HF_HOME="${HF_HOME:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false
export USE_HUB_KERNELS=false

export MODEL_ID="${MODEL_ID:-openbmb/MiniCPM5-15B-A2.5B}"
export MODEL_DIR="${MODEL_DIR:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/MiniCPM5-15B-A2.5B}"
export MODEL_LABEL="${MODEL_LABEL:-MiniCPM5-15B-A2.5B}"
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/venvs/minicpm5/bin/python}"

# Active MoE parameters per token, 28 full-attention layers, 32*128 head dim.
export N_ACTIVE="${N_ACTIVE:-2.53e9}"
export N_FULL="${N_FULL:-28}"
export D_ATT="${D_ATT:-4096}"
export MAX_NEW="${MAX_NEW:-512}"
export N_PREFIXES="${N_PREFIXES:-16}"
export BATCH="${BATCH:-2}"

cd "$PROBE_ROOT" || exit 1
