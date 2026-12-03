#!/bin/bash
# Build causal-conv1d from source against the env's torch (cu124).
# Only needs nvcc, not a GPU, so it can run on the login node.
set -uo pipefail

source /etc/profile.d/modules.sh 2>/dev/null || source /usr/local/Modules/init/bash 2>/dev/null
module load cuda/12.4 || { echo "module load cuda/12.4 failed"; exit 1; }
export CUDA_HOME=/hpc2ssd/softwares/cuda/cuda-12.4

PY=/hpc2ssd/JH_DATA/spooler/dsaa2012_065/miniforge3/envs/cwd-tradeoff/bin/python
echo "nvcc: $(which nvcc)"
echo "CUDA_HOME=$CUDA_HOME"
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
echo "gcc: $(which gcc) $(gcc --version | head -1)"

MAX_JOBS=8 "$PY" -m pip install --no-build-isolation causal-conv1d 2>&1 | tail -25
echo "=== verify ==="
"$PY" -c "
import importlib.metadata as md
try:
    print('causal-conv1d', md.version('causal-conv1d'))
except Exception as e:
    print('metadata missing:', e)
import torch
if torch.cuda.is_available():
    import causal_conv1d
    print('causal_conv1d import OK', causal_conv1d.__version__)
else:
    print('no GPU here; import compiled module skipped')
"
