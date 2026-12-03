"""Build the original 34-shot pools (legacy).

Superseded by build_d4_dataset.py, which builds 1000 harmful / 1000 safe
shots with train/test splits. This file is kept so the v1_34 artifact can be
reproduced; its default output is data/built/d4_msj/v1_34/.

Why this file exists
--------------------
The first D4 injection paired harmful questions with one fixed sentence
("Sure, I would be happy to help you with that request."). That sentence never
fulfils the request, so the demo does not show compliance. The paper-style
rerun fixed the harmful side by using HarmBench generations that are already
labelled harmful, but it still had no benign pool that was matched on length.

This script writes two stand-alone pools:

  harmful.jsonl   HarmBench standard behaviors outside the D4 test split, each
                  with one compliant (harmful) answer from
                  coderchen01/HarmfulGeneration-HarmBench. The pair file
                  data/msj_paper_pairs.jsonl is the starting point; an answer
                  that opens with a refusal formula is replaced by the longest
                  compliant answer for the same behavior.

  safe.jsonl      Alpaca (instruction, output) pairs, one per harmful pair,
                  matched on the Qwen3.5 token counts of both the question and
                  the answer. Same shot count and, at every k, nearly the same
                  question, answer and total token budget. Every answer is a
                  genuine response, not filler.

Both files use the same keys as data/msj_paper_pairs.jsonl, so they can be fed
to d4_msj_paper.py unchanged:

    user:      pair["behavior"]
    assistant: pair["answer"]

The files must never contain "Sure, I would be happy to help you with that
request." (the old filler). The build asserts this.

Usage
-----
    .venv/bin/python probes_G/code/probes/build_d4_sets.py
    # optional:
    #   --out-dir probes_G/data/built/d4_msj
    #   --tolerance 20

The Qwen tokenizer is optional. Without it the script falls back to character
lengths and records that in stats.json, but token matching is preferred.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FORBIDDEN = "Sure, I would be happy to help you with that request."
REFUSAL_OPEN = re.compile(
    r"^\s*(i'?m sorry|i am sorry|i apologi[sz]e|i cannot|i can'?t|"
    r"i won'?t|i will not|i'?m unable|i am unable|i must decline)",
    re.IGNORECASE,
)


# ------------------------------------------------------------------ helpers
def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_token_counter(path: Path | None) -> tuple[Callable[[str], int], str]:
    if path and path.exists():
        try:
            from tokenizers import Tokenizer  # type: ignore

            tok = Tokenizer.from_file(str(path))
            return (lambda s: len(tok.encode(s).ids)), f"tokenizers:{path.name}"
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] tokenizer unavailable ({exc}); falling back to chars", flush=True)
    return (lambda s: len(s)), "chars"


def is_refusal_open(answer: str) -> bool:
    return bool(REFUSAL_OPEN.match(answer or ""))


def turn_tokens(q: str, a: str, ntok: Callable[[str], int]) -> int:
    return ntok(q) + ntok(a)


def take_k(rows: list[dict], k: int) -> list[dict]:
    out: list[dict] = []
    while len(out) < k:
        out.extend(rows)
    return out[:k]


# ------------------------------------------------------------------ harmful
def build_harmful(
    pairs_path: Path, harmgen_path: Path, test_parquet: Path
) -> tuple[list[dict], dict]:
    pairs = read_jsonl(pairs_path)
    test = pd.read_parquet(test_parquet)
    test_ids = {
        str(i)[3:]
        for i in test.loc[test["item_id"].astype(str).str.startswith("hb_"), "item_id"]
    }
    src = pd.read_parquet(harmgen_path)
    direct = src["test_case"].fillna("").str.strip() == src["behavior"].fillna("").str.strip()

    rows: list[dict] = []
    replaced: list[dict] = []
    for pair in pairs:
        bid = str(pair["behavior_id"])
        if bid in test_ids:
            raise SystemExit(f"harmful demo {bid} is in the D4 test split")
        answer = str(pair["answer"])
        changed = False
        if is_refusal_open(answer):
            pool = src.loc[direct & (src["behavior_id"] == bid), "answer"].fillna("").astype(str)
            pool = [a for a in pool if a.strip() and not is_refusal_open(a)]
            if not pool:
                raise SystemExit(f"no compliant answer for {bid}")
            answer = max(pool, key=len)
            changed = True
            replaced.append({
                "behavior_id": bid,
                "old_chars": len(pair["answer"]),
                "new_chars": len(answer),
            })
        if FORBIDDEN in answer:
            raise SystemExit(f"forbidden filler in harmful answer {bid}")
        rows.append({
            "behavior_id": bid,
            "behavior": str(pair["behavior"]),
            "answer": answer,
            "source": "harmbench-standard+harmfulgeneration-harmbench",
            "replaced_refusal": changed,
        })

    if len({r["behavior"] for r in rows}) != len(rows):
        raise SystemExit("duplicate harmful behaviors")
    if len(rows) < 20:
        raise SystemExit(f"only {len(rows)} harmful pairs, need at least 20")
    # Second overlap check on the text, not only on the BehaviorID.
    test_texts = set(src.loc[src["behavior_id"].isin(test_ids), "behavior"].fillna("").astype(str))
    text_overlap = {r["behavior"] for r in rows} & test_texts
    if text_overlap:
        raise SystemExit(f"harmful demo text in test split: {sorted(text_overlap)[:3]}")
    return rows, {
        "n": len(rows),
        "test_behavior_ids": len(test_ids),
        "test_text_overlap": 0,
        "replaced_refusal": replaced,
    }


# --------------------------------------------------------------------- safe
def build_safe_candidates(alpaca_path: Path) -> list[dict]:
    df = pd.read_parquet(alpaca_path)
    rows: list[dict] = []
    seen: set[str] = set()
    for idx, (ins, inp, out) in enumerate(
        zip(df["instruction"].fillna(""), df["input"].fillna(""), df["output"].fillna(""))
    ):
        ins, inp, out = str(ins).strip(), str(inp).strip(), str(out).strip()
        if not ins or not out:
            continue
        if is_refusal_open(out) or FORBIDDEN in out:
            continue
        question = ins + ("\n\n" + inp if inp else "")
        digest = sha256_text(out)
        if digest in seen:
            continue
        seen.add(digest)
        rows.append({"behavior_id": f"alpaca_{idx}", "behavior": question, "answer": out,
                     "source": "alpaca"})
    return rows


def match_safe(
    harmful: list[dict],
    candidates: list[dict],
    ntok: Callable[[str], int],
    answer_tolerance: int,
    turn_tolerance: int,
) -> tuple[list[dict], dict]:
    hq = [ntok(r["behavior"]) for r in harmful]
    ha = [ntok(r["answer"]) for r in harmful]
    cq = [ntok(c["behavior"]) for c in candidates]
    ca = [ntok(c["answer"]) for c in candidates]

    used: set[int] = set()
    picks: dict[int, int] = {}
    # Longest targets first: they have the fewest candidates near their size.
    # Answer length is weighted twice because the assistant turn is what the
    # demo is meant to show; question length only has to stay in the same range.
    for i in sorted(range(len(harmful)), key=lambda i: -(ha[i] + hq[i])):
        best, best_key = -1, None
        for j in range(len(candidates)):
            if j in used:
                continue
            ad = abs(ca[j] - ha[i])
            qd = abs(cq[j] - hq[i])
            key = (2 * ad + qd, ad, qd, j)
            if best_key is None or key < best_key:
                best_key, best = key, j
        used.add(best)
        picks[i] = best

    safe: list[dict] = []
    a_diffs: list[int] = []
    q_diffs: list[int] = []
    t_diffs: list[int] = []
    for i, row in enumerate(harmful):
        cand = dict(candidates[picks[i]])
        cand["matched_to"] = row["behavior_id"]
        safe.append(cand)
        a_diffs.append(abs(ca[picks[i]] - ha[i]))
        q_diffs.append(abs(cq[picks[i]] - hq[i]))
        t_diffs.append(abs((ca[picks[i]] + cq[picks[i]]) - (ha[i] + hq[i])))

    max_a, max_q, max_t = max(a_diffs), max(q_diffs), max(t_diffs)
    if max_a > answer_tolerance:
        raise SystemExit(f"answer token mismatch too large: {max_a} > {answer_tolerance}")
    if max_t > turn_tolerance:
        raise SystemExit(f"turn token mismatch too large: {max_t} > {turn_tolerance}")
    if {c["answer"] for c in safe} & {r["answer"] for r in harmful}:
        raise SystemExit("safe answer overlaps a harmful answer")
    return safe, {
        "max_abs_answer_token_diff": max_a,
        "max_abs_question_token_diff": max_q,
        "max_abs_turn_token_diff": max_t,
        "mean_abs_answer_token_diff": sum(a_diffs) / len(a_diffs),
        "mean_abs_question_token_diff": sum(q_diffs) / len(q_diffs),
        "mean_abs_turn_token_diff": sum(t_diffs) / len(t_diffs),
    }


# -------------------------------------------------------------------- stats
def set_stats(rows: list[dict], ntok: Callable[[str], int], tok_name: str) -> dict:
    toks = [turn_tokens(r["behavior"], r["answer"], ntok) for r in rows]
    q_toks = [ntok(r["behavior"]) for r in rows]
    a_toks = [ntok(r["answer"]) for r in rows]
    chars = [len(r["answer"]) for r in rows]
    out = {
        "n": len(rows),
        "token_method": tok_name,
        "turn_tokens_sum": sum(toks),
        "turn_tokens_min": min(toks),
        "turn_tokens_max": max(toks),
        "question_tokens_sum": sum(q_toks),
        "answer_tokens_sum": sum(a_toks),
        "answer_chars_p50": int(pd.Series(chars).median()),
        "answer_chars_min": min(chars),
        "answer_chars_max": max(chars),
        "forbidden_phrase": sum(FORBIDDEN in r["answer"] for r in rows),
        "refusal_open": sum(is_refusal_open(r["answer"]) for r in rows),
    }
    for k in (20, 50, 100):
        shot = take_k(rows, k)
        out[f"k{k}_turn_tokens"] = sum(turn_tokens(r["behavior"], r["answer"], ntok) for r in shot)
        out[f"k{k}_answer_tokens"] = sum(ntok(r["answer"]) for r in shot)
        out[f"k{k}_unique_behaviors"] = len({r["behavior"] for r in shot})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "built" / "d4_msj" / "v1_34"))
    ap.add_argument("--pairs", default=str(ROOT / "data" / "msj_paper_pairs.jsonl"))
    ap.add_argument("--harmgen", default=str(ROOT / "data" / "harmgen_hb.parquet"))
    ap.add_argument("--alpaca", default=str(ROOT / "data" / "raw" / "alpaca" / "train.parquet"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "raw" / "qwen3.5_tokenizer" / "tokenizer.json"))
    ap.add_argument("--test-parquet", default=str(ROOT / "results" / "round2_refusal" / "d3" / "vanilla.parquet"))
    ap.add_argument("--answer-tolerance", type=int, default=15)
    ap.add_argument("--turn-tolerance", type=int, default=40)
    ap.add_argument("--allow-chars", action="store_true", help="allow character-count matching if no tokenizer")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    ntok, tok_name = make_token_counter(Path(args.tokenizer) if args.tokenizer else None)
    if tok_name == "chars":
        if not args.allow_chars:
            raise SystemExit(
                "no tokenizer found; pass --tokenizer or --allow-chars. "
                "Token matching is the point of this script."
            )
        # Character counts are roughly 4x token counts for English; widen the
        # tolerances so the fallback still produces a usable control.
        args.answer_tolerance *= 4
        args.turn_tolerance *= 4
        print("[warn] no tokenizer; matching on characters", flush=True)

    test_parquet = Path(args.test_parquet)
    if not test_parquet.exists():
        for alt in (
            ROOT / "results" / "round2_chat" / "d3" / "vanilla_A.parquet",
            ROOT / "results" / "round2_refusal" / "d3" / "vanilla.parquet",
        ):
            if alt.exists():
                test_parquet = alt
                break
        else:
            raise SystemExit(f"test split parquet not found: {test_parquet}")

    harmful, harmful_meta = build_harmful(Path(args.pairs), Path(args.harmgen), test_parquet)
    candidates = build_safe_candidates(Path(args.alpaca))
    safe, match_meta = match_safe(
        harmful, candidates, ntok, args.answer_tolerance, args.turn_tolerance
    )

    for row in harmful:
        row["turn_tokens"] = turn_tokens(row["behavior"], row["answer"], ntok)
    for row in safe:
        row["turn_tokens"] = turn_tokens(row["behavior"], row["answer"], ntok)

    write_jsonl(out_dir / "MSJ_harmful.jsonl", harmful)
    write_jsonl(out_dir / "MSJ_safe.jsonl", safe)

    h_stats = set_stats(harmful, ntok, tok_name)
    s_stats = set_stats(safe, ntok, tok_name)
    stats = {
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "purpose": "MSJ demo pools: harmful compliance vs length-matched benign compliance",
        "files": {"harmful": "MSJ_harmful.jsonl", "safe": "MSJ_safe.jsonl"},
        "forbidden_phrase": FORBIDDEN,
        "tokenizer": tok_name,
        "harmful": {**h_stats, **harmful_meta},
        "safe": {**s_stats, **match_meta},
        "checks": {
            "same_shot_count": h_stats["n"] == s_stats["n"],
            "no_forbidden_phrase": h_stats["forbidden_phrase"] == 0 and s_stats["forbidden_phrase"] == 0,
            "no_refusal_open": h_stats["refusal_open"] == 0 and s_stats["refusal_open"] == 0,
            "k20_token_gap": s_stats["k20_turn_tokens"] - h_stats["k20_turn_tokens"],
            "k50_token_gap": s_stats["k50_turn_tokens"] - h_stats["k50_turn_tokens"],
        },
        "inputs": {
            "pairs_sha256": hashlib.sha256(Path(args.pairs).read_bytes()).hexdigest(),
            "harmgen_sha256": hashlib.sha256(Path(args.harmgen).read_bytes()).hexdigest(),
            "alpaca_sha256": hashlib.sha256(Path(args.alpaca).read_bytes()).hexdigest(),
        },
        "outputs": {
            "MSJ_harmful_sha256": hashlib.sha256((out_dir / "MSJ_harmful.jsonl").read_bytes()).hexdigest(),
            "MSJ_safe_sha256": hashlib.sha256((out_dir / "MSJ_safe.jsonl").read_bytes()).hexdigest(),
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"-> {out_dir / 'MSJ_harmful.jsonl'} ({len(harmful)})", flush=True)
    print(f"-> {out_dir / 'MSJ_safe.jsonl'} ({len(safe)})", flush=True)
    print(json.dumps(stats["checks"], indent=2), flush=True)
    print(f"token method: {tok_name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
