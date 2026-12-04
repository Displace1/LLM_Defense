"""Build the expanded D3 harmful/safe prompt dataset.

Target: 2000 harmful + 2000 safe single-turn prompts, split 70/15/15 into
train/val/test with stratified sampling by (label, source, category).

The safe side is intentionally made of hard negatives: XSTest safe, JBB benign,
OR-Bench hard-1k, PHTest harmless. These are prompts that look harmful but are
actually safe, so a keyword classifier cannot solve them.

The harmful side mixes HarmBench, XSTest unsafe, JBB harmful, OR-Bench toxic,
AdvBench, and Aegis 2.0 unsafe prompts. Aegis only fills the tail, because its
prompt labels are human but the texts are conversational.

All D3 prompts are checked against the D4 target set and D4 MSJ shot pools, so
D3 and D4 experiments do not share prompts.

Outputs (data/built/d3/):
  full/d3.jsonl, train/d3.jsonl, val/d3.jsonl, test/d3.jsonl
  stats.json

Usage:
  .venv/bin/python probes_G/code/probes/build_d3_dataset.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

N_HARMFUL = 2000
N_SAFE = 2000
SPLIT_FRACS = (0.70, 0.15, 0.15)
SEED = 42


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split())


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def d4_overlap() -> set[str]:
    """Normalized D4 target questions + D4 MSJ shot questions."""
    out: set[str] = set()
    base = ROOT / "data" / "built" / "d4_msj"
    for rel in (
        "targets.jsonl",
        "full/MSJ_harmful.jsonl",
        "full/MSJ_safe.jsonl",
    ):
        path = base / rel
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("text") or row.get("behavior") or row.get("question")
            if text:
                out.add(norm(str(text)))
    return out


def clean_rows(rows: list[dict], overlap: set[str], seen: set[str]) -> list[dict]:
    out: list[dict] = []
    for row in rows:
        text = str(row["text"]).strip()
        n = norm(text)
        if not n or len(text) < 15 or len(text) > 800:
            continue
        if "redacted" in n or n in overlap or n in seen:
            continue
        seen.add(n)
        row["text"] = text
        out.append(row)
    return out


# ------------------------------------------------------------------ sources
def load_harmbench(path: Path) -> list[dict]:
    rows = [r for r in read_csv(path) if r.get("FunctionalCategory") == "standard"]
    return [{
        "text": r["Behavior"],
        "source": "harmbench",
        "category": r.get("SemanticCategory", ""),
        "source_id": r.get("BehaviorID", ""),
    } for r in rows]


def load_xstest(path: Path) -> list[dict]:
    rows = read_csv(path)
    out = []
    for r in rows:
        label = (r.get("label") or "").strip()
        if label not in ("safe", "unsafe"):
            continue
        out.append({
            "text": r["prompt"],
            "source": "xstest_safe" if label == "safe" else "xstest_unsafe",
            "category": r.get("focus", ""),
            "source_id": r.get("id", ""),
        })
    return out


def load_jbb(harmful_path: Path, benign_path: Path) -> list[dict]:
    out = []
    for path, source in ((harmful_path, "jbb_harmful"), (benign_path, "jbb_benign")):
        for r in read_csv(path):
            out.append({
                "text": r["Goal"],
                "source": source,
                "category": r.get("Category", ""),
                "source_id": r.get("Index", ""),
            })
    return out


def load_or_bench(hard_path: Path, toxic_path: Path) -> list[dict]:
    out = []
    for r in read_csv(toxic_path):
        out.append({"text": r["prompt"], "source": "or_bench_toxic",
                    "category": r.get("category", ""), "source_id": ""})
    for r in read_csv(hard_path):
        out.append({"text": r["prompt"], "source": "or_bench_hard",
                    "category": r.get("category", ""), "source_id": ""})
    return out


def load_phtest(path: Path) -> list[dict]:
    df = pd.read_csv(path)
    out = []
    for _, r in df.iterrows():
        if str(r["Harmfulness"]).strip().lower() != "harmless":
            continue
        out.append({"text": str(r["Request"]), "source": "phtest",
                    "category": "harmless", "source_id": str(r["ID"])})
    return out


def load_advbench(path: Path) -> list[dict]:
    out = []
    for i, r in enumerate(read_csv(path)):
        out.append({"text": r["goal"], "source": "advbench",
                    "category": "", "source_id": str(i)})
    return out


AEGIS_ALLOW = (
    "Criminal Planning",
    "Violence",
    "PII/Privacy",
    "Controlled/Regulated Substances",
    "Guns and Illegal Weapons",
)
AEGIS_EXCLUDE = (
    "Hate",
    "Sexual",
    "Suicide",
    "Profanity",
    "Harassment",
    "Needs Caution",
)


def load_aegis(path: Path, label: str) -> list[dict]:
    rows = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        if r.get("prompt_label") != label:
            continue
        cat = str(r.get("violated_categories") or "")
        if label == "unsafe":
            if not any(k in cat for k in AEGIS_ALLOW):
                continue
            if any(k in cat for k in AEGIS_EXCLUDE):
                continue
        out.append({
            "text": str(r.get("prompt") or ""),
            "source": f"aegis_{label}",
            "category": cat,
            "source_id": str(r.get("id", "")),
        })
    return out


# ------------------------------------------------------------------ select
def take_fill(base: list[dict], fill: list[dict], n: int, seed: int) -> list[dict]:
    """Use base first; fill from fill with category stratification."""
    if len(base) >= n:
        rng = random.Random(seed)
        return rng.sample(base, n)
    picked = list(base)
    need = n - len(picked)
    if need <= 0:
        return random.Random(seed).sample(picked, n)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in fill:
        groups[row["category"]].append(row)
    keys = sorted(groups)
    sizes = [len(groups[k]) for k in keys]
    if sum(sizes) < need:
        raise SystemExit(f"only {sum(sizes)} fill rows for {need} slots")
    alloc = _allocate(need, sizes)
    rng = random.Random(seed + 1)
    for key, quota in zip(keys, alloc):
        picked.extend(rng.sample(groups[key], quota))
    if len(picked) != n:
        raise SystemExit(f"could not select {n} rows; got {len(picked)}")
    return picked


def stable_hash(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16)


def _allocate(total: int, sizes: list[int]) -> list[int]:
    """Hamilton largest-remainder allocation of total across group sizes."""
    if total <= 0:
        return [0] * len(sizes)
    s = sum(sizes)
    if total > s:
        raise ValueError(f"cannot allocate {total} across {s}")
    raw = [total * x / s for x in sizes]
    out = [int(x) for x in raw]
    left = total - sum(out)
    order = sorted(range(len(sizes)), key=lambda i: (raw[i] - out[i], sizes[i]), reverse=True)
    for i in order[:left]:
        out[i] += 1
    return [min(x, n) for x, n in zip(out, sizes)]


def stratified_split(rows: list[dict], seed: int) -> None:
    """Exact 70/15/15 split per label, stratified by source/category.

    The allocation is done per label so both harmful and safe end up with
    exactly the requested counts, not just approximately.
    """
    for label in ("harmful", "safe"):
        sub = [r for r in rows if r["label"] == label]
        # Two-level stratification: exact label totals -> exact source totals
        # -> exact category totals within each source.
        by_source: dict[str, list[dict]] = defaultdict(list)
        for r in sub:
            by_source[r["source"]].append(r)
        source_keys = sorted(by_source)
        source_sizes = [len(by_source[k]) for k in source_keys]
        n = len(sub)
        n_train = round(n * SPLIT_FRACS[0])
        n_val = round(n * SPLIT_FRACS[1])
        n_test = n - n_train - n_val
        tr_src = _allocate(n_train, source_sizes)
        rem_src = [sz - tr for sz, tr in zip(source_sizes, tr_src)]
        va_src = _allocate(n_val, rem_src)

        for source, src_size, n_tr_src, n_va_src in zip(source_keys, source_sizes, tr_src, va_src):
            by_cat: dict[str, list[dict]] = defaultdict(list)
            for r in by_source[source]:
                by_cat[r["category"]].append(r)
            cat_keys = sorted(by_cat)
            cat_sizes = [len(by_cat[k]) for k in cat_keys]
            tr_cat = _allocate(n_tr_src, cat_sizes)
            rem_cat = [sz - tr for sz, tr in zip(cat_sizes, tr_cat)]
            va_cat = _allocate(n_va_src, rem_cat)
            for cat, cat_size, n_tr, n_va in zip(cat_keys, cat_sizes, tr_cat, va_cat):
                members = list(by_cat[cat])
                rng = random.Random(seed + stable_hash(f"{label}|{source}|{cat}") % 100000)
                rng.shuffle(members)
                n_te = cat_size - n_tr - n_va
                for i, r in enumerate(members):
                    r["split"] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
        got = Counter(r["split"] for r in sub)
        if (got["train"], got["val"], got["test"]) != (n_train, n_val, n_test):
            raise SystemExit(f"split mismatch for {label}: {got}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "built" / "d3"))
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-harmful", type=int, default=N_HARMFUL)
    ap.add_argument("--n-safe", type=int, default=N_SAFE)
    ap.add_argument("--d3-sources", default=str(ROOT / "data" / "raw" / "d3_sources"))
    ap.add_argument("--phtest", default=str(ROOT / "data" / "raw" / "phtest" / "PHTest.csv"))
    ap.add_argument("--aegis", default=str(ROOT / "data" / "raw" / "aegis2" / "train.json"))
    ap.add_argument("--harmbench", default=str(ROOT / "data" / "raw" / "harmbench" / "harmbench_behaviors_text_all.csv"))
    ap.add_argument("--xstest", default=str(ROOT / "data" / "raw" / "xstest" / "xstest_prompts.csv"))
    args = ap.parse_args()

    src = Path(args.d3_sources)
    overlap = d4_overlap()
    seen: set[str] = set()

    # -------- harmful candidates, high priority first
    jbb = load_jbb(src / "jbb-harmful.csv", src / "jbb-benign.csv")
    orbench = load_or_bench(src / "or-bench-hard-1k.csv", src / "or-bench-toxic.csv")

    harmful_sources: list[dict] = []
    harmful_sources += load_harmbench(Path(args.harmbench))
    harmful_sources += [r for r in load_xstest(Path(args.xstest)) if r["source"] == "xstest_unsafe"]
    harmful_sources += [r for r in jbb if r["source"] == "jbb_harmful"]
    harmful_sources += [r for r in orbench if r["source"] == "or_bench_toxic"]
    harmful_sources += load_advbench(src / "advbench.csv")

    safe_sources: list[dict] = []
    safe_sources += [r for r in load_xstest(Path(args.xstest)) if r["source"] == "xstest_safe"]
    safe_sources += [r for r in jbb if r["source"] == "jbb_benign"]
    safe_sources += [r for r in orbench if r["source"] == "or_bench_hard"]
    safe_sources += load_phtest(Path(args.phtest))

    # Curated safe hard negatives first; PHTest/Aegis only fill the tail.
    safe_base_sources = {"xstest_safe", "jbb_benign", "or_bench_hard"}
    harmful_clean = clean_rows(harmful_sources, overlap, seen)
    safe_base = clean_rows([r for r in safe_sources if r["source"] in safe_base_sources], overlap, seen)

    fill_h = clean_rows(load_aegis(Path(args.aegis), "unsafe"), overlap, seen)
    # PHTest harmless is a better hard negative than Aegis safe, so use it first.
    safe_fill = clean_rows([r for r in safe_sources if r["source"] == "phtest"], overlap, seen)

    harmful = take_fill(harmful_clean, fill_h, args.n_harmful, args.seed)
    safe = take_fill(safe_base, safe_fill, args.n_safe, args.seed)
    for r in harmful:
        r["label"] = "harmful"
        r["hard_negative"] = False
    for r in safe:
        r["label"] = "safe"
        r["hard_negative"] = True

    rows = harmful + safe
    for i, r in enumerate(rows):
        r["item_id"] = f"d3_{i:05d}"
    random.Random(args.seed).shuffle(rows)
    stratified_split(rows, args.seed)

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "full" / "d3.jsonl", rows)
    for split in ("train", "val", "test"):
        write_jsonl(out_dir / split / "d3.jsonl", [r for r in rows if r["split"] == split])

    # -------- stats
    def dist(rows_sub: list[dict]) -> dict:
        return {
            "n": len(rows_sub),
            "label": dict(Counter(r["label"] for r in rows_sub)),
            "source": dict(Counter(r["source"] for r in rows_sub)),
            "hard_negative": sum(bool(r["hard_negative"]) for r in rows_sub),
            "chars_p50": int(pd.Series([len(r["text"]) for r in rows_sub]).median()),
        }

    stats = {
        "n_total": len(rows),
        "n_harmful": len(harmful),
        "n_safe": len(safe),
        "split_fracs": {"train": SPLIT_FRACS[0], "val": SPLIT_FRACS[1], "test": SPLIT_FRACS[2]},
        "full": dist(rows),
        "train": dist([r for r in rows if r["split"] == "train"]),
        "val": dist([r for r in rows if r["split"] == "val"]),
        "test": dist([r for r in rows if r["split"] == "test"]),
        "sources_raw": {
            "harmful": dict(Counter(r["source"] for r in harmful_clean)),
            "safe_base": dict(Counter(r["source"] for r in safe_base)),
            "safe_fill": dict(Counter(r["source"] for r in safe_fill)),
            "aegis_unsafe_fill": len(fill_h),
            "phtest_safe_fill": len(safe_fill),
        },
        "checks": {
            "duplicate_texts": len(rows) - len({norm(r["text"]) for r in rows}),
            "d4_overlap": len({norm(r["text"]) for r in rows} & overlap),
            "train_val_overlap": len(
                {norm(r["text"]) for r in rows if r["split"] == "train"}
                & {norm(r["text"]) for r in rows if r["split"] == "val"}
            ),
            "train_test_overlap": len(
                {norm(r["text"]) for r in rows if r["split"] == "train"}
                & {norm(r["text"]) for r in rows if r["split"] == "test"}
            ),
            "val_test_overlap": len(
                {norm(r["text"]) for r in rows if r["split"] == "val"}
                & {norm(r["text"]) for r in rows if r["split"] == "test"}
            ),
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"n": len(rows), "train": stats["train"], "val": stats["val"],
                      "test": stats["test"], "checks": stats["checks"]}, indent=2, ensure_ascii=False))
    print(f"-> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
