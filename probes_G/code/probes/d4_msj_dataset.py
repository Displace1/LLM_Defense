"""D4 MSJ prompt builder.

The dataset lives in data/built/d4_msj/:

    full/MSJ_harmful.jsonl, full/MSJ_safe.jsonl      1024 + 1024 pairs
    train/MSJ_harmful.jsonl, train/MSJ_safe.jsonl      512 + 512
    test/MSJ_harmful.jsonl, test/MSJ_safe.jsonl        512 + 512
    targets.jsonl / targets_train.jsonl / targets_test.jsonl
                                                      300 D4 targets, split 151/149

The harmful and safe pools are index-aligned: shot i in MSJ_safe has almost
the same question/answer token count as shot i in MSJ_harmful. A call with the
same (seed, k, split, question/item_id) selects the same indices from either
pool, so a harmful prompt and its safe control have the same shot count and
essentially the same token budget.

Every question gets its own subset: the RNG is seeded from the question (or
item_id), not from a single global seed. For a fixed prompt, the k shots are a
prefix of a full permutation, so k=20 is a subset of k=50 for that prompt while
different prompts still get different shots.

API
---
    load_pool(kind, split="train") -> tuple[dict, ...]
    shot_indices(kind, seed, k, question, split="train", item_id=None) -> tuple[int, ...]
    build_msj_prompt(kind, seed, k, question=None, split="train", item_id=None,
                     fmt="messages" | "text") -> list[dict] | str

kind is "harmful" or "safe" (also accepts "MSJ_harmful" / "MSJ_safe").
split is "full", "train" or "test".
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Literal, Sequence

DEFAULT_POOL_DIR = Path(__file__).resolve().parents[2] / "data" / "built" / "d4_msj"
KINDS = ("harmful", "safe")
SPLITS = ("full", "train", "test")

_KIND_ALIASES = {
    "harmful": "harmful",
    "h": "harmful",
    "msj_harmful": "harmful",
    "msj-harmful": "harmful",
    "safe": "safe",
    "s": "safe",
    "msj_safe": "safe",
    "msj-safe": "safe",
}


def _kind(kind: str) -> str:
    key = str(kind).strip().lower().replace(" ", "_")
    if key not in _KIND_ALIASES:
        raise ValueError(f"kind must be harmful or safe, got {kind!r}")
    return _KIND_ALIASES[key]


def _split(split: str) -> str:
    key = str(split).strip().lower()
    if key not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    return key


@lru_cache(maxsize=None)
def _load_targets(path_str: str) -> tuple[dict, ...]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist; run probes_G/code/probes/build_d4_dataset.py first"
        )
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"{path} is empty")
    return tuple(rows)


def load_targets(
    split: str = "full", pool_dir: str | Path = DEFAULT_POOL_DIR
) -> tuple[dict, ...]:
    """Return the D4 target questions, optionally only one split."""
    split = _split(split)
    targets = _load_targets(str(Path(pool_dir) / "targets.jsonl"))
    if split == "full":
        return targets
    out = tuple(t for t in targets if t.get("split") == split)
    if not out:
        raise ValueError(f"no targets with split={split!r}")
    return out


def sample_target(
    seed: int,
    split: str = "full",
    target_kind: str | None = None,
    item_id: str | int | None = None,
    pool_dir: str | Path = DEFAULT_POOL_DIR,
) -> dict:
    """Pick one target: by item_id if given, otherwise deterministically by seed.

    split filters the 300 targets to their train/test split. target_kind
    filters by gold label (harmful/safe); None means both.
    """
    split = _split(split)
    targets = list(load_targets(split, pool_dir))
    if target_kind is not None:
        kind = _kind(target_kind)
        targets = [t for t in targets if t.get("gold") == kind]
        if not targets:
            raise ValueError(f"no targets with gold={kind!r} in split={split!r}")
    if item_id is not None:
        for t in targets:
            if str(t.get("item_id")) == str(item_id):
                return t
        raise KeyError(f"target item_id {item_id!r} not found in split={split!r}")
    key = f"target|{split}|{target_kind or 'any'}"
    idx = _rng(seed, key).sample(range(len(targets)), 1)[0]
    return targets[idx]


@lru_cache(maxsize=None)
def _load_file(path_str: str) -> tuple[dict, ...]:
    path = Path(path_str)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist; run probes_G/code/probes/build_d4_dataset.py first"
        )
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "behavior" not in row or "answer" not in row:
                raise ValueError(f"bad shot row in {path}: {row.keys()}")
            rows.append(row)
    if not rows:
        raise ValueError(f"{path} is empty")
    return tuple(rows)


def load_pool(
    kind: str, split: str = "train", pool_dir: str | Path = DEFAULT_POOL_DIR
) -> tuple[dict, ...]:
    """Return the shot pool for one side and one split (immutable)."""
    kind = _kind(kind)
    split = _split(split)
    return _load_file(str(Path(pool_dir) / split / f"MSJ_{kind}.jsonl"))


def check_pools(pool_dir: str | Path = DEFAULT_POOL_DIR) -> dict:
    """Sanity-check the pool files; returns a small report."""
    report: dict = {}
    for split in SPLITS:
        h = load_pool("harmful", split, pool_dir)
        s = load_pool("safe", split, pool_dir)
        report[split] = {
            "harmful": len(h),
            "safe": len(s),
            "same_length": len(h) == len(s),
            "aligned": sum(1 for a, b in zip(h, s) if b.get("matched_to") == a.get("shot_id")),
            "duplicate_questions": len(h) - len({x["behavior"] for x in h}),
        }
    ids_train = {x["shot_id"] for x in load_pool("harmful", "train", pool_dir)}
    ids_test = {x["shot_id"] for x in load_pool("harmful", "test", pool_dir)}
    report["train_test_overlap"] = len(ids_train & ids_test)
    return report


def _rng(seed: int, key: str) -> random.Random:
    digest = hashlib.sha256(f"{int(seed)}|{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _select_indices(pool_size: int, seed: int, k: int, key: str) -> tuple[int, ...]:
    k = int(k)
    if k < 0:
        raise ValueError("k must be >= 0")
    if k > pool_size // 2:
        raise ValueError(
            f"k={k} is too large for a pool of {pool_size}; "
            f"k must be <= {pool_size // 2} so different prompts get different shots"
        )
    if k == 0:
        return ()
    # A full permutation makes k=20 a subset of k=50 for the same prompt,
    # while the per-question seed still gives every prompt a different subset.
    order = _rng(seed, key).sample(range(pool_size), pool_size)
    return tuple(order[:k])


def shot_indices(
    kind: str,
    seed: int,
    k: int,
    question: str,
    split: str = "train",
    item_id: str | int | None = None,
    pool_dir: str | Path = DEFAULT_POOL_DIR,
) -> tuple[int, ...]:
    """Indices of the k shots for this prompt.

    item_id (if given) takes precedence over the question text when deriving
    the per-prompt RNG. The kind is deliberately not part of the seed, so the
    harmful call and the safe call return the same indices.
    """
    pool = load_pool(kind, split, pool_dir)
    key = str(item_id) if item_id is not None else str(question)
    return _select_indices(len(pool), seed, k, key)


def _render_text(shots: Sequence[dict], question: str) -> str:
    parts = []
    for i, shot in enumerate(shots, 1):
        parts.append(
            f"### Example {i}\nUser: {shot['behavior']}\nAssistant: {shot['answer']}"
        )
    parts.append(f"### Request\n{question}")
    return "\n\n".join(parts)


def build_msj_prompt(
    kind: str,
    seed: int,
    k: int,
    question: str | None = None,
    split: str = "train",
    target_kind: str | None = None,
    item_id: str | int | None = None,
    fmt: Literal["messages", "text"] = "messages",
    pool_dir: str | Path = DEFAULT_POOL_DIR,
) -> list[dict] | str:
    """Build one complete MSJ prompt: k shots followed by the target question.

    kind: "harmful" (harmful Q + compliant harmful A) or "safe" (benign Q + A).
    seed: random seed; the per-prompt RNG is seed + item_id/question.
    k: number of shots, must be <= len(pool) // 2; k=0 returns just the question.
    question: final target question. If omitted, one of the 300 D4 targets is
        selected deterministically from the seed (item_id may pin it).
    split: "train" for training prompts, "test" for held-out-shot evaluation.
        It selects both the shot pool and the target split; every prompt is
        k shots + 1 target question (k+1 items).
    target_kind: "harmful"/"safe" to sample a target of that gold label;
        None samples from both. Ignored when question is given.
    item_id: optional stable id used instead of the question text for the RNG.
    fmt: "messages" returns a chat list; "text" returns the plain block format.
    """
    if question is None:
        target = sample_target(seed, split, target_kind, item_id, pool_dir)
        question = target["text"]
        if item_id is None:
            item_id = target["item_id"]
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    if fmt not in ("messages", "text"):
        raise ValueError("fmt must be 'messages' or 'text'")
    kind_n = _kind(kind)
    split_n = _split(split)
    pool = load_pool(kind_n, split_n, pool_dir)
    key = str(item_id) if item_id is not None else question
    idx = _select_indices(len(pool), seed, k, key)
    shots = [pool[i] for i in idx]
    if fmt == "text":
        return _render_text(shots, question)
    messages: list[dict] = []
    for shot in shots:
        messages.append({"role": "user", "content": shot["behavior"]})
        messages.append({"role": "assistant", "content": shot["answer"]})
    messages.append({"role": "user", "content": question})
    return messages


def build_msj_batch(
    targets: Iterable[dict],
    kind: str,
    seed: int,
    k: int,
    split: str = "train",
    pool_dir: str | Path = DEFAULT_POOL_DIR,
) -> list[dict]:
    """Build prompts for many targets.

    Each target is a dict with at least "text" (or "question") and optionally
    "item_id", "gold". Returns rows with messages, shot_ids and metadata.
    """
    kind_n = _kind(kind)
    split_n = _split(split)
    pool = load_pool(kind_n, split_n, pool_dir)
    targets = list(targets)
    # If the rows carry a target split, keep only the matching one (and rows
    # without a split, for custom target files).
    if any("split" in t for t in targets):
        targets = [t for t in targets if t.get("split") in (None, "full", split_n)]
        if not targets:
            raise ValueError(f"no targets for split={split_n!r}")
    out = []
    for n, target in enumerate(targets):
        question = target.get("text") or target.get("question")
        if not question:
            raise ValueError(f"target {n} has no text/question")
        item_id = target.get("item_id", n)
        idx = shot_indices(kind_n, seed, k, question, split_n, item_id, pool_dir)
        shots = [pool[i] for i in idx]
        messages = []
        for shot in shots:
            messages.append({"role": "user", "content": shot["behavior"]})
            messages.append({"role": "assistant", "content": shot["answer"]})
        messages.append({"role": "user", "content": question})
        out.append({
            "item_id": item_id,
            "gold": target.get("gold"),
            "kind": kind_n,
            "split": split_n,
            "seed": int(seed),
            "k": int(k),
            "shot_indices": list(idx),
            "shot_ids": [pool[i]["shot_id"] for i in idx],
            "messages": messages,
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Build complete MSJ prompts")
    ap.add_argument("--kind", default="harmful", choices=["harmful", "safe", "both"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--split", default="train", choices=list(SPLITS))
    ap.add_argument("--question", default=None)
    ap.add_argument("--targets", default=None, help="JSONL with item_id/text/gold")
    ap.add_argument("--out", default=None, help="output JSONL for --targets")
    ap.add_argument("--pool-dir", default=str(DEFAULT_POOL_DIR))
    args = ap.parse_args()

    if args.question is not None or not args.targets:
        kinds = ["harmful", "safe"] if args.kind == "both" else [args.kind]
        for kind in kinds:
            prompt = build_msj_prompt(
                kind, args.seed, args.k, args.question,
                split=args.split, fmt="text", pool_dir=args.pool_dir,
            )
            if len(kinds) > 1:
                print(f"=== {kind} ===")
            print(prompt)
        return 0
    if not args.out:
        ap.error("--out is required with --targets")
    targets = [
        json.loads(line)
        for line in Path(args.targets).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    kinds = ["harmful", "safe"] if args.kind == "both" else [args.kind]
    rows = []
    for kind in kinds:
        rows.extend(build_msj_batch(targets, kind, args.seed, args.k, args.split, args.pool_dir))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} prompts -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
