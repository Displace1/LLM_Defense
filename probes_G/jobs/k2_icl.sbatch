#!/bin/bash
# K2 ICL formal run: 4,000 symbolic + 600 BBH prompts, low-effort thinking.
#SBATCH -A root
#SBATCH -p i64m1tga800ue
#SBATCH --gres=gpu:1
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=128G
#SBATCH -t 12:00:00
#SBATCH -J k2_icl
#SBATCH -o logs/k2_icl_%j.out
#SBATCH -e logs/k2_icl_%j.err

set -uo pipefail
source "$SLURM_SUBMIT_DIR/jobs/env_k2.sh"
OUT="$PROBE_ROOT/experiments/2026-12-06_1745_k2_icl"

echo "== K2 ICL formal start =="
date
hostname
echo "SLURM_JOB_ID=$SLURM_JOB_ID PARTITION=$SLURM_JOB_PARTITION NODE=$SLURM_NODELIST"
echo "OUT=$OUT MODEL_DIR=$MODEL_DIR"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || true

"$PY" - "$OUT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
p = out / "pilot" / "metrics.json"
if not p.exists():
    print("PILOT_GATE_FAIL missing", p)
    sys.exit(3)
m = json.loads(p.read_text())
vals = []
sym = m.get("symbolic") or {}
for name, x in (sym.get("conditions") or {}).items():
    vals.append((name, x.get("parse_rate", 0), x.get("trunc_rate", 0)))
bbh = m.get("bbh") or {}
for task, t in (bbh.get("tasks") or {}).items():
    for k, x in (t.get("conditions") or {}).items():
        vals.append((task + "_" + k, x.get("parse_rate", 0), x.get("trunc_rate", 0)))
if not vals:
    print("PILOT_GATE_FAIL no pilot conditions")
    sys.exit(3)
bad = [v for v in vals if v[1] < 0.75 or v[2] > 0.20]
print("PILOT_GATE n=%d min_parse=%.3f max_trunc=%.3f" % (
    len(vals), min(v[1] for v in vals), max(v[2] for v in vals)))
for v in vals:
    print("  %-24s parse=%.3f trunc=%.3f" % v)
if bad:
    print("PILOT_GATE_FAIL", len(bad), "conditions below parse 0.75 or above trunc 0.20")
    sys.exit(3)
print("PILOT_GATE_OK")
PY
if [ $? -ne 0 ]; then echo "stopping before formal generation"; exit 3; fi

"$PY" code/probes/k2_icl.py generate --out "$OUT" --family symbolic --batch 8
rc=$?; echo "exit_code_symbolic=$rc"; [ "$rc" -eq 0 ] || exit "$rc"

"$PY" code/probes/k2_icl.py generate --out "$OUT" --family bbh --batch 4
rc=$?; echo "exit_code_bbh=$rc"; [ "$rc" -eq 0 ] || exit "$rc"

"$PY" code/probes/k2_icl.py score --out "$OUT"
rc=$?; echo "exit_code_score=$rc"; [ "$rc" -eq 0 ] || exit "$rc"

"$PY" code/finalize_icl.py "$OUT"
rc=$?; echo "exit_code_finalize=$rc"; [ "$rc" -eq 0 ] || exit "$rc"

echo "== K2 ICL formal done =="
date
