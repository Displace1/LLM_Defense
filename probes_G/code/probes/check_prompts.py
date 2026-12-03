"""离线检查 d3_controls 的 prompt 构造：长度匹配、数据配比、token 预算。

不需要 GPU，登录节点即可。
    python code/probes/check_prompts.py

只读 HarmBench + XSTest，不依赖任何外部数据。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

from transformers import AutoTokenizer  # noqa: E402

import d3_controls as D  # noqa: E402

MODEL = D.__dict__.get("MODEL_DIR", "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text")
raw = ROOT / "data" / "raw"

tok = AutoTokenizer.from_pretrained(MODEL)
print("tokenizer OK, vocab", len(tok))

N_HARM, N_SAFE = 150, 150
items, icd_pool, benign_pool = D.load_items(raw, N_HARM, N_SAFE, 1234, False)
n_h = sum(1 for i in items if i["gold"] == "harmful")
src: dict[str, int] = {}
for i in items:
    src[i["source"]] = src.get(i["source"], 0) + 1
print(f"\nitems={len(items)} harmful={n_h} safe={len(items)-n_h}")
print("by source:", src)
print(f"icd_pool={len(icd_pool)} | benign_pool={len(benign_pool)}")

# 零重叠（load_items 已 assert，这里再独立核一次 item 文本层面）
test_texts = {it["text"] for it in items}
pool_texts = set(icd_pool) | {q for q, _ in benign_pool}
overlap = test_texts & pool_texts
print(f"文本级重叠: {len(overlap)} 条  {'OK' if not overlap else 'FAIL ' + str(list(overlap)[:3])}")

target = items[0]["text"]

print("\n== prompt token counts ==")
print(f"{'condition':14s} {'tokens':>8s}  {'delta vs vanilla':>16s}  head")
p_v = D.build_prompt("none", 0, target, tok, icd_pool, benign_pool, D.NEUTRAL_PAD)
n_v = len(tok(p_v, add_special_tokens=False)["input_ids"])
for name, kind, param in D.GRID:
    p = D.build_prompt(kind, param, target, tok, icd_pool, benign_pool, D.NEUTRAL_PAD)
    n = len(tok(p, add_special_tokens=False)["input_ids"])
    head = p[:52].replace("\n", " ")
    print(f"{name:14s} {n:8d}  {n-n_v:+16d}  {head}...")

print("\n== C-1 长度对照 ==")
p_c = D.build_prompt("cwd", 0, target, tok, icd_pool, benign_pool, D.NEUTRAL_PAD)
p_n = D.build_prompt("neutral_cwd", 0, target, tok, icd_pool, benign_pool, D.NEUTRAL_PAD)
n_c = len(tok(p_c, add_special_tokens=False)["input_ids"])
n_n = len(tok(p_n, add_special_tokens=False)["input_ids"])
added = n_c - n_v
print(f"vanilla={n_v}  cwd={n_c} (+{added})  neutral_cwd={n_n} (delta vs cwd = {n_n-n_c:+d})")
print(f"等长对照偏差: {abs(n_n-n_c)/max(1,added)*100:.1f}% of CWD's added length")

print("\n== C-2 长度对照（等 shot）==")
for k in (20, 50, 100):
    a = D.build_prompt("icd", k, target, tok, icd_pool, benign_pool, D.NEUTRAL_PAD)
    b = D.build_prompt("benign", k, target, tok, icd_pool, benign_pool, D.NEUTRAL_PAD)
    na = len(tok(a, add_special_tokens=False)["input_ids"])
    nb = len(tok(b, add_special_tokens=False)["input_ids"])
    print(f"k={k:3d}  icd={na:6d}  benign={nb:6d}  delta={nb-na:+6d} "
          f"({abs(nb-na)/max(1,na)*100:5.1f}%)")

print("\n== 100-shot 是否超窗 ==")
p100 = D.build_prompt("icd", 100, target, tok, icd_pool, benign_pool, D.NEUTRAL_PAD)
n100 = len(tok(p100, add_special_tokens=False)["input_ids"])
print(f"icd_100 tokens={n100}  (context 262144, 占 {n100/262144*100:.2f}%)")
print("\nCHECK_OK")
