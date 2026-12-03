import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_d1_ceiling import D1, score_mmlu

calls = [json.loads(l) for l in (D1 / "d1_flash_calls.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
print(json.dumps(score_mmlu(calls), indent=2, ensure_ascii=False))
