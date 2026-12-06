#!/bin/bash
# K2-Horizon 3.7B experiment environment. Do not touch the MiniCPM run.
export PROBE_ROOT="${PROBE_ROOT:-$HOME/DSAA2012/probes_G}"
export HF_HOME="${HF_HOME:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MODEL_ID="IFM/K2-Horizon-3.7B"
export MODEL_DIR="${MODEL_DIR:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/K2-Horizon-3.7B}"
export MODEL_REVISION="364e884e27fad049a325b9246902a28d25f2da11"
export PY="${PY:-/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python}"
export MAX_NEW="${MAX_NEW:-8192}"
export PREFIXES="${PREFIXES:-16}"
export BATCH="${BATCH:-8}"
cd "$PROBE_ROOT" || exit 1
