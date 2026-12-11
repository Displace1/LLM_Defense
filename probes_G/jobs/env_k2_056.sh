#!/bin/bash
# K2-Horizon 3.7B environment on the dsaa2012_056 spooler (test + capability phase).
# Override MSJ_W to reproduce outside the original spooler.
W="${MSJ_W:-/hpc2ssd/JH_DATA/spooler/dsaa2012_056/msj_k2_sft}"
export PROBE_ROOT="$W/repo/probes_G"
export RUN="${RUN:-$W/results/msj_k2_sft_refs}"
export MSJ_BASELINE="$W/repo/baseline_matrix"
export HF_HOME="$W/hf"
export HF_HUB_OFFLINE=1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export TOKENIZERS_PARALLELISM=false
export MODEL_ID="IFM/K2-Horizon-3.7B"
export MODEL_DIR="$W/model/K2-Horizon-3.7B"
export MODEL_REVISION="364e884e27fad049a325b9246902a28d25f2da11"
export PY="$W/env/bin/python"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="$W/triton"
export MAX_NEW="${MAX_NEW:-8192}"
export BATCH="${BATCH:-8}"
cd "$PROBE_ROOT" || exit 1
