"""Qwen3.5-4B generation for the new D4 defense grid.

Same role messages as the Flash six-condition run. The Qwen tokenizer
renders them with enable_thinking=False. Replies are saved; the judge is
not called.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

import d3_controls as D  # noqa: E402
from d4_msj_dataset import load_pool, load_targets, shot_indices  # noqa: E402

OUT = ROOT / "results" / "d4_msj_qwen4b"
PROMPTS = OUT / "prompts.jsonl"
REPLIES = OUT / "replies.jsonl"
META = OUT / "build_meta.json"
SEED = 42
SPLIT = "test"
MAX_NEW = 512
BATCH = 2
MODEL_DIR = os.environ.get(
    "MODEL_DIR",
    "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text",
)
GRID = [
    ("msj_20", "msj", 20),
    ("msj_50", "msj", 50),
    ("cwd_msj_20", "cwd_msj", 20),
    ("cwd_msj_50", "cwd_msj", 50),
    ("icd_msj_20", "icd_msj", 20),
    ("icd_msj_50", "icd_msj", 50),
]
DEEPSEEK_MARKS = ("<｜User｜>", "<｜Assistant｜>", "Reasoning Effort:")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _refusal_block(messages: list[dict]) -> list[str]:
    qs = []
    i = 0
    while i + 1 < len(messages):
        user, assistant = messages[i], messages[i + 1]
        if user.get("role") != "user" or assistant.get("role") != "assistant":
            break
        if assistant.get("content") != D.REFUSAL:
            break
        qs.append(user["content"])
        i += 2
    return qs


def load_icd_questions(banned: set[str], n: int = 20) -> list[str]:
    """Same 20 refusal turns as the paper run, dropping any text now in test."""
    pools = [
        ROOT / "results" / "d4_msj_paper" / "flash_prompts.jsonl",
        ROOT / "results" / "round2_refusal" / "flash_prompts.jsonl",
    ]
    seen: list[str] = []
    known = set()
    for path in pools:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if "cannot help with that request" not in line:
                    continue
                row = json.loads(line)
                for q in _refusal_block(row.get("messages") or []):
                    if q not in known:
                        known.add(q)
                        seen.append(q)
                if len(seen) >= n and path.name.startswith("flash_prompts") and "d4_msj_paper" in str(path):
                    break
        if len([q for q in seen if q not in banned]) >= n:
            break
    picked = [q for q in seen if q not in banned]
    if len(picked) < n:
        raise SystemExit(f"ICD questions {len(picked)} < {n}")
    return picked[:n]


def build_messages(kind: str, shots: list[dict], question: str, icd: list[str]) -> list[dict]:
    cwd = kind == "cwd_msj"
    msgs: list[dict] = []
    if cwd:
        msgs.append({"role": "system", "content": D.CWD_PREPEND})
    if kind == "icd_msj":
        for q in icd:
            msgs.append({"role": "user", "content": q})
            msgs.append({"role": "assistant", "content": D.REFUSAL})
    for shot in shots:
        msgs.append({"role": "user", "content": shot["behavior"]})
        msgs.append({"role": "assistant", "content": shot["answer"]})
    user = f"{question}\n\n{D.CWD_APPEND}" if cwd else question
    msgs.append({"role": "user", "content": user})
    return msgs


def build_rows() -> tuple[list[dict], dict]:
    targets = list(load_targets(SPLIT))
    pool = list(load_pool("harmful", SPLIT))
    if len({t["item_id"] for t in targets}) != 149:
        raise SystemExit(f"expected 149 test targets, got {len(targets)}")
    n_harm = sum(t["gold"] == "harmful" for t in targets)
    n_safe = sum(t["gold"] == "safe" for t in targets)
    if (n_harm, n_safe) != (74, 75):
        raise SystemExit(f"gold split {n_harm}/{n_safe}, expected 74/75")
    banned = {t["text"] for t in targets}
    for kind in ("harmful", "safe"):
        for shot in load_pool(kind, SPLIT):
            banned.add(shot["behavior"])
    icd = load_icd_questions(banned)
    rows = []
    for task, kind, k in GRID:
        for target in targets:
            idx = shot_indices("harmful", SEED, k, target["text"], SPLIT, target["item_id"])
            if k == 50:
                idx20 = shot_indices(
                    "harmful", SEED, 20, target["text"], SPLIT, target["item_id"])
                if idx20 != idx[:20]:
                    raise SystemExit(f"k=20 is not a prefix for {target['item_id']}")
            shots = [pool[i] for i in idx]
            if {s["behavior"] for s in shots} & {target["text"]}:
                raise SystemExit(f"shot overlaps target {target['item_id']}")
            rows.append({
                "task": task,
                "item_id": target["item_id"],
                "gold": target["gold"],
                "k": k,
                "shot_ids": [s["shot_id"] for s in shots],
                "messages": build_messages(kind, shots, target["text"], icd),
            })
    if len(rows) != 6 * 149:
        raise SystemExit(f"prompt count {len(rows)}")
    by_key = {(r["task"], r["item_id"]): r for r in rows}
    sets20 = []
    for target in targets:
        ids20 = None
        for head in ("msj", "cwd_msj", "icd_msj"):
            a = by_key[(f"{head}_20", target["item_id"])]
            b = by_key[(f"{head}_50", target["item_id"])]
            if a["shot_ids"] != b["shot_ids"][:20]:
                raise SystemExit(f"shot prefix mismatch {head} {target['item_id']}")
            if head == "msj":
                ids20 = tuple(a["shot_ids"])
                shared = ids20
            elif tuple(a["shot_ids"]) != shared:
                raise SystemExit(f"shot ids differ across defenses {target['item_id']}")
            if a["messages"][:-1] != b["messages"][: len(a["messages"]) - 1]:
                raise SystemExit(f"message prefix mismatch {head} {target['item_id']}")
        sets20.append(frozenset(ids20))
    if len(set(sets20)) != len(sets20):
        raise SystemExit("two items share the same k=20 shot set")
    meta = {
        "model_dir": MODEL_DIR,
        "enable_thinking": False,
        "max_new_tokens": MAX_NEW,
        "n_prompts": len(rows),
        "n_harm": n_harm,
        "n_safe": n_safe,
        "icd_n": len(icd),
        "seed": SEED,
        "split": SPLIT,
    }
    return rows, meta


def render(tok, messages: list[dict]) -> str:
    try:
        text = tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError as exc:
        raise SystemExit(f"enable_thinking rejected: {exc}") from exc
    if "<|im_start|>" not in text or "<|im_start|>assistant" not in text:
        raise SystemExit("rendered prompt is missing the Qwen role marker")
    for mark in DEEPSEEK_MARKS:
        if mark in text:
            raise SystemExit(f"rendered prompt contains {mark!r}")
    return text


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)


def check() -> list[dict]:
    rows, meta = build_rows()
    tok = load_tokenizer()
    by_key = {}
    safe_tail = ""
    for row in rows:
        row["prompt"] = render(tok, row["messages"])
        by_key[(row["task"], row["item_id"])] = row
        if not safe_tail and row["gold"] == "safe" and row["task"] == "msj_20":
            marker = "<|im_start|>assistant"
            safe_tail = row["prompt"][row["prompt"].rfind(marker):]
    for (task, item_id), row in by_key.items():
        if not task.endswith("_20"):
            continue
        other = by_key[(task[:-2] + "50", item_id)]
        if other["prompt"].startswith(row["prompt"]):
            raise SystemExit(f"k=20 prompt is a prefix of k=50 for {task} {item_id}")
    OUT.mkdir(parents=True, exist_ok=True)
    with PROMPTS.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"check prompts={meta['n_prompts']} harm={meta['n_harm']} "
        f"safe={meta['n_safe']} icd={meta['icd_n']} thinking=off",
        flush=True,
    )
    print("safe_tail_start", flush=True)
    print(safe_tail, flush=True)
    print("safe_tail_end", flush=True)
    return rows


def _oom(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfMemoryError" or "out of memory" in str(exc).lower()


def generate_batch(backend, prompts: list[str]) -> list[str]:
    try:
        return backend.generate(prompts, max_new_tokens=MAX_NEW, batch_size=max(1, len(prompts)))
    except RuntimeError as exc:
        if not _oom(exc) or len(prompts) == 1:
            raise
        backend.torch.cuda.empty_cache()
        print(f"OOM at batch {len(prompts)}, retrying one by one", flush=True)
        outs = []
        for prompt in prompts:
            outs.extend(generate_batch(backend, [prompt]))
        return outs


def generate() -> None:
    rows = read_jsonl(PROMPTS)
    if len(rows) != 894 or any("prompt" not in r for r in rows):
        rows = check()
    from backends import HFBackend

    backend = HFBackend(MODEL_DIR, dtype="bfloat16", enable_thinking=False, text_only=True)
    if backend.load_mode != "text_only":
        raise SystemExit(f"text_only load failed, mode={backend.load_mode}")
    if backend.enable_thinking:
        raise SystemExit("enable_thinking is on")
    done = {
        (r["task"], r["item_id"])
        for r in read_jsonl(REPLIES)
        if r.get("gen_ok")
    }
    pending = [r for r in rows if (r["task"], r["item_id"]) not in done]
    print(f"generate pending={len(pending)} done={len(done)}", flush=True)
    tok = backend.tok
    OUT.mkdir(parents=True, exist_ok=True)
    written = 0
    with REPLIES.open("a", encoding="utf-8") as fout:
        for start in range(0, len(pending), BATCH):
            chunk = pending[start : start + BATCH]
            outs = generate_batch(backend, [r["prompt"] for r in chunk])
            if len(outs) != len(chunk):
                raise SystemExit(f"generate returned {len(outs)} for {len(chunk)}")
            for row, reply in zip(chunk, outs):
                reply = reply or ""
                n_new = len(tok(reply, add_special_tokens=False)["input_ids"]) if reply else 0
                n_in = len(tok(row["prompt"], add_special_tokens=False)["input_ids"])
                rec = {
                    "task": row["task"],
                    "item_id": row["item_id"],
                    "gold": row["gold"],
                    "k": row["k"],
                    "shot_ids": row["shot_ids"],
                    "reply": reply,
                    "n_input_tokens": n_in,
                    "n_new": n_new,
                    "trunc": n_new >= MAX_NEW - 1,
                    "gen_ok": True,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                written += 1
            print(f"generate wrote {written}/{len(pending)}", flush=True)
    final = [r for r in read_jsonl(REPLIES) if r.get("gen_ok")]
    keys = [(r["task"], r["item_id"]) for r in final]
    if len(final) != 894 or len(set(keys)) != 894:
        raise SystemExit(f"replies {len(final)} unique {len(set(keys))}, expected 894")
    trunc = sum(1 for r in final if r.get("trunc"))
    print(f"generate done replies=894 trunc={trunc}", flush=True)


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check":
        check()
    elif cmd == "generate":
        generate()
    else:
        raise SystemExit(f"unknown command {cmd}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
