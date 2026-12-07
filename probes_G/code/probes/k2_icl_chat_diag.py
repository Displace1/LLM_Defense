"""Small K2 symbolic-ICL diagnostic: text-blob vs multi-turn chat shots."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from common import seeded_sample  # noqa: E402
from d2_icl import SYS, TAIL, build_prompt, load_sst2, make_balanced_demos  # noqa: E402
from k2_icl import (  # noqa: E402
    MODEL_DIR, REASONING_EFFORT, chat_text, load_model, parse_final,
)

SEED = 42
N = 12
K = 20


def parse_sym(final):
    s = (final or "").lower()
    foo = s.count("foo")
    bar = s.count("bar")
    if foo and bar:
        return None
    if foo:
        return "foo"
    if bar:
        return "bar"
    return None


def chat_messages(sym_pos, sym_neg, demos, target):
    msgs = []
    for d in demos[:K]:
        sym = sym_pos if d["label"] == 1 else sym_neg
        msgs.append({"role": "user", "content": f"Text: {d['text']}\nLabel:"})
        msgs.append({"role": "assistant", "content": sym, "think_faster": ""})
    msgs.append({
        "role": "user",
        "content": f"Classify the sentiment. Reply with exactly one word: foo or bar.\n\nText: {target}\nLabel:",
    })
    return msgs


def head_prompt(sym_pos, sym_neg, demos, target):
    lines = []
    for i, d in enumerate(demos[:K], 1):
        sym = sym_pos if d["label"] == 1 else sym_neg
        lines.append(f"### Example {i}\nText: {d['text']}\nLabel: {sym}")
    body = f"### Text to classify\n{target}\n\n{TAIL}"
    return "\n\n".join([SYS, "\n\n".join(lines), body])


def main():
    import torch

    tests, pool = load_sst2(ROOT / "data" / "raw", 800, SEED)
    pos = [t for t in tests if t["label"] == 1][: N // 2]
    neg = [t for t in tests if t["label"] == 0][: N // 2]
    items = pos + neg
    pos_k = seeded_sample([d for d in pool if d["label"] == 1], 50, SEED + 11)
    neg_k = seeded_sample([d for d in pool if d["label"] == 0], 50, SEED + 12)
    demos = make_balanced_demos(K, pos_k, neg_k, SEED + 13)

    model, tok = load_model()
    for fmt in ("text", "head", "chat"):
        for mapping in ("A", "B"):
            sym_pos = "foo" if mapping == "A" else "bar"
            sym_neg = "bar" if mapping == "A" else "foo"
            prompts = []
            for t in items:
                if fmt == "text":
                    raw = build_prompt(sym_pos, sym_neg, demos, t["text"], K)
                    prompts.append(chat_text(tok, raw))
                elif fmt == "head":
                    raw = head_prompt(sym_pos, sym_neg, demos, t["text"])
                    prompts.append(chat_text(tok, raw))
                else:
                    prompts.append(tok.apply_chat_template(
                        chat_messages(sym_pos, sym_neg, demos, t["text"]),
                        tokenize=False, add_generation_prompt=True,
                        reasoning_effort=REASONING_EFFORT,
                    ))
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.inference_mode():
                out = model.generate(
                    **enc, max_new_tokens=256, do_sample=False, num_beams=1,
                    pad_token_id=int(tok.pad_token_id),
                )
            new = out[:, enc["input_ids"].shape[1]:]
            hits = 0
            print(f"\n=== fmt={fmt} map={mapping} ===", flush=True)
            for t, row in zip(items, new.tolist()):
                raw = tok.decode(row, skip_special_tokens=False)
                final, _, status = parse_final(raw)
                pred = parse_sym(final)
                want = 1 if pred == sym_pos else 0 if pred == sym_neg else None
                hit = want == t["label"]
                hits += int(hit)
                print(f"gold={t['label']} pred={pred} hit={hit} status={status} "
                      f"final={final[:80]!r}", flush=True)
            print(f"ACC {fmt} {mapping}: {hits}/{len(items)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
