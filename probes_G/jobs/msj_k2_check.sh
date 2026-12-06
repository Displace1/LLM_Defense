#!/bin/bash
# CPU-side prompt construction and audit for K2, all four k.
set -euo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_k2.sh"
for K in 0 8 32 128; do
  "$PY" code/probes/run_msj_k2_prefix.py check --k "$K" --condition both \
    --out "$OUT/k$K" --prefixes "$PREFIXES"
done
