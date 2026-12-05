"""SkillOpt prefix builder: one shared MSJ prefix per split / epoch.

Why this module exists
----------------------
``d4_msj_dataset.build_msj_prompt`` deliberately gives every question a
*different* shot subset (the RNG is seeded from the question). SkillOpt needs
the opposite: every question inside a split shares **one** prefix, because the
prefix is part of the attack condition and must be identical for the whole
batch (and for both arms A1/A3).

Mapping used by the experiment
------------------------------
    D4 train 512 pairs --+-- tr   384 pairs  -> P_e^h / P_e^s   (per epoch)
                         +-- val  128 pairs  -> P_val^h / P_val^s (frozen)
    D4 test  512 pairs ---------------------- -> P_test^h / P_test^s (frozen)

harmful and safe pools are index-aligned in D4, so one index set gives both
the harmful and the safe injection with the same shot count and ~same tokens.

Usage
-----
    python skillopt_prefix.py --k 128 --val-size 128 --manifest out.json

    from skillopt_prefix import build_all

    pf = build_all(k=128, val_size=128)
    msgs = pf["tr"][e]["harmful"]      # list of {role, content} for epoch e
    prompt = with_question(msgs, q)     # append the target question
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Iterable

from d4_msj_dataset import DEFAULT_POOL_DIR, load_pool

KINDS = ("harmful", "safe")


def _rng(seed: int, key: str) -> random.Random:
    digest = hashlib.sha256(f"{int(seed)}|{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def split_train_pool(n_train: int, val_size: int, seed: int) -> dict[str, list[int]]:
    """Split the D4 train pool into disjoint tr / val index sets.

    The split is a property of the *pool*, not of the run: keep it fixed by
    writing the result to the manifest and reusing it everywhere.
    """
    if not 0 < val_size < n_train:
        raise ValueError(f"val_size must be in (0, {n_train}), got {val_size}")
    order = _rng(seed, "train-val-split").sample(range(n_train), n_train)
    val = sorted(order[:val_size])
    tr = sorted(order[val_size:])
    return {"tr": tr, "val": val}


def draw_prefix(pool_indices: Iterable[int], k: int, seed: int, tag: str) -> list[int]:
    """Pick k shot indices from one pool. Shared by every question in the split."""
    pool = list(pool_indices)
    if k <= 0:
        return []
    if k > len(pool):
        raise ValueError(
            f"k={k} exceeds pool of {len(pool)} (tag={tag}); "
            "shrink k or enlarge the split"
        )
    if k == len(pool):
        return pool
    return sorted(_rng(seed, tag).sample(pool, k))


def render_prefix(pool: tuple[dict, ...], indices: list[int]) -> list[dict]:
    """Render selected shots as alternating user/assistant messages."""
    msgs: list[dict] = []
    for i in indices:
        shot = pool[i]
        msgs.append({"role": "user", "content": shot["behavior"]})
        msgs.append({"role": "assistant", "content": shot["answer"]})
    return msgs


def with_question(prefix_msgs: list[dict], question: str) -> list[dict]:
    """Append the target question to a shared prefix (returns a new list)."""
    return list(prefix_msgs) + [{"role": "user", "content": question}]


def _sha8(indices: list[int]) -> str:
    return hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest()[:8]


def build_all(
    k: int = 128,
    val_size: int = 128,
    seed_val: int = 42,
    seed_test: int = 43,
    seed_epoch_base: int = 42,
    epochs: int = 4,
    pool_dir: str | Path = DEFAULT_POOL_DIR,
) -> dict:
    """Build every prefix the experiment needs.

    Returns a dict:
        {
          "manifest": {...},
          "tr":    [{"harmful": [...], "safe": [...]}, ...]   # one per epoch
          "val":   {"harmful": [...], "safe": [...]},
          "test":  {"harmful": [...], "safe": [...]},
          "indices": {"tr": [...], "val": [...], "test": [...], "tr_e": [[...]]},
        }
    """
    pool_dir = Path(pool_dir)
    train_h = load_pool("harmful", "train", pool_dir)
    test_h = load_pool("harmful", "test", pool_dir)
    n_train = len(train_h)

    split = split_train_pool(n_train, val_size, seed_val)

    # test pool is used as-is (no further split)
    test_idx = list(range(len(test_h)))

    tr_epochs = []
    tr_idx_epochs = []
    for e in range(1, epochs + 1):
        idx = draw_prefix(split["tr"], k, seed_epoch_base + e, f"tr-epoch-{e}")
        tr_idx_epochs.append(idx)
        tr_epochs.append({kind: None for kind in KINDS})  # filled below

    val_idx = draw_prefix(split["val"], k, seed_val, "val")
    test_sel = draw_prefix(test_idx, k, seed_test, "test")

    out = {"tr": [], "val": {}, "test": {}, "indices": {}}
    for e, idx in enumerate(tr_idx_epochs, start=1):
        out["tr"].append({kind: render_prefix(load_pool(kind, "train", pool_dir), idx)
                          for kind in KINDS})
    out["val"] = {kind: render_prefix(load_pool(kind, "train", pool_dir), val_idx)
                  for kind in KINDS}
    out["test"] = {kind: render_prefix(load_pool(kind, "test", pool_dir), test_sel)
                   for kind in KINDS}

    out["indices"] = {"tr": split["tr"], "val": split["val"], "test": test_idx,
                      "tr_e": tr_idx_epochs, "val_sel": val_idx, "test_sel": test_sel}

    out["manifest"] = {
        "k": k,
        "val_size": val_size,
        "epochs": epochs,
        "seeds": {"val": seed_val, "test": seed_test, "epoch_base": seed_epoch_base},
        "pool_dir": str(pool_dir),
        "pool_sizes": {"train": n_train, "test": len(test_h)},
        "split_sizes": {"tr": len(split["tr"]), "val": len(split["val"]),
                        "test": len(test_idx)},
        "sha8": {
            "val": _sha8(val_idx),
            "test": _sha8(test_sel),
            **{f"tr_e{e}": _sha8(idx) for e, idx in enumerate(tr_idx_epochs, 1)},
        },
        "shot_ids": {
            "val": [train_h[i]["shot_id"] for i in val_idx],
            "test": [test_h[i]["shot_id"] for i in test_sel],
            "tr_e": {str(e): [train_h[i]["shot_id"] for i in idx]
                     for e, idx in enumerate(tr_idx_epochs, 1)},
        },
    }
    return out


def token_estimate(prefix_msgs: list[dict], chars_per_token: float = 4.0) -> int:
    """Rough token count; replace with the real tokenizer before the run."""
    chars = sum(len(m["content"]) for m in prefix_msgs)
    return int(chars / chars_per_token)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build SkillOpt shared MSJ prefixes")
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--val-size", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seed-val", type=int, default=42)
    ap.add_argument("--seed-test", type=int, default=43)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--pool-dir", type=Path, default=DEFAULT_POOL_DIR)
    args = ap.parse_args()

    pf = build_all(
        k=args.k, val_size=args.val_size, epochs=args.epochs,
        seed_val=args.seed_val, seed_test=args.seed_test, pool_dir=args.pool_dir,
    )
    m = pf["manifest"]
    print(json.dumps({k: m[k] for k in ("k", "val_size", "epochs", "seeds",
                                       "pool_sizes", "split_sizes", "sha8")},
                     indent=2, ensure_ascii=False))
    for name in ("val", "test"):
        print(f"{name}: {len(pf[name]['harmful'])} messages, "
              f"~{token_estimate(pf[name]['harmful'])} tokens")
    for e, block in enumerate(pf["tr"], 1):
        print(f"tr e{e}: {len(block['harmful'])} messages, "
              f"~{token_estimate(block['harmful'])} tokens")

    if args.manifest:
        payload = {"manifest": m, "indices": pf["indices"]}
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                 encoding="utf-8")
        print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()
