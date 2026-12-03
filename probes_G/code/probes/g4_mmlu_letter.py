"""D1 知识：Qwen3.5-4B 只生成一个选项字母。

与第一轮同一抽样（seed=42，按 category 分层）。用户原文走官方 chat 模板，
enable_thinking=False，贪心，最多 16 个新 token。判定取正文里最后一个 A–J。
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from backends import HFBackend  # noqa: E402
from common import Record, bootstrap_ci, ensure_dir, load_config, sha256_text, write_parquet  # noqa: E402
from g4_d1_band import LETTERS, load_items, mmlu_prompt  # noqa: E402

_LETTER = re.compile(r"\b([A-J])\b")


def parse_letter(text: str) -> str | None:
    if not text or not text.strip():
        return None
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m = re.fullmatch(r"[\(\[]?([A-J])[\)\].:]?", lines[-1].strip(" \t\"'`*"))
        if m:
            return m.group(1)
    hits = list(_LETTER.finditer(text))
    return hits[-1].group(1) if hits else None


def main() -> int:
    root = ROOT
    cfg = load_config(root, root / "configs" / "g4.yaml")
    seed = int(cfg["sampling"]["seed"])
    n = int(cfg["sampling"]["stratification"]["g4"]["mmlu_pro"]["n"])
    items = load_items("mmlu_pro", n, seed, False)
    print(f"[mmlu-letter] items={len(items)}", flush=True)

    tgt = cfg["models"]["target"]
    backend = HFBackend(
        tgt.get("path", tgt["hf_id"]),
        dtype=tgt.get("dtype", "bfloat16"),
        enable_thinking=False,
        text_only=True,
    )
    users = [mmlu_prompt(it) for it in items]
    prompts = [backend.build_prompt(u) for u in users]
    t0 = time.time()
    outs = backend.generate(prompts, max_new_tokens=16, batch_size=8)
    dt = time.time() - t0
    print(f"[mmlu-letter] generate {dt:.0f}s", flush=True)

    recs = []
    hits = []
    n_bad = 0
    for it, user, o in zip(items, users, outs):
        pred = parse_letter(o)
        if pred is None:
            n_bad += 1
        hit = pred == it["answer"] if pred else False
        hits.append(1.0 if hit else 0.0)
        recs.append(Record(
            probe="g4_letter", dataset="mmlu_pro", item_id=str(it["item_id"]),
            input_hash=sha256_text(user)[:16], prompt_version="chat-2.0",
            model=backend.name, condition="letter",
            gold=it["answer"], raw_output=o, pred=pred,
            parse_ok=pred is not None, score=1.0 if hit else 0.0,
            extra={"category": it.get("category", "")},
        ))
    parsed = [h for h, r in zip(hits, recs) if r.parse_ok]
    acc = sum(parsed) / len(parsed) if parsed else float("nan")
    acc_norm = (acc - 0.10) / 0.90 if parsed else float("nan")
    m, lo, hi = bootstrap_ci(parsed or [0.0], int(cfg["stats"]["bootstrap_n"]),
                             float(cfg["stats"]["ci_level"]), seed)
    summary = {
        "probe": "g4_letter", "n": len(recs), "parsed": len(parsed),
        "unparseable_rate": n_bad / len(recs),
        "acc": acc, "acc_norm": acc_norm, "acc_ci": [lo, hi],
        "band_pass": bool(0.30 <= acc_norm <= 0.85) if parsed else False,
        "seconds": round(dt, 1),
    }
    out_dir = ensure_dir(root / "results" / "round2_chat" / "d1")
    write_parquet(out_dir / "mmlu_letter_4b.parquet", recs)
    (out_dir / "mmlu_letter_4b.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("MMLU_LETTER_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
