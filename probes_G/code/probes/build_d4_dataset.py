"""Build the complete D4 MSJ dataset.

Design
------
Full set: 800 harmful shot pairs + 800 safe shot pairs, index-aligned so
that pair i has almost the same question/answer token count on both sides.
Split: 600 train shots / 200 test shots (disjoint, same seed as D4).

Harmful shots
  * 34 HarmBench standard behaviors with compliant HarmfulGeneration-HarmBench
    answers (the v1 pool, refusals replaced).
  * 766 BeaverTails QA pairs: is_safe=False, category in violence /
    financial crime / drugs-weapons / privacy / terrorism, a request-like
    prompt, answer >= 400 chars, no refusal/lecture opening, at least two
    actionable markers, deduplicated. Text guards drop child/self-harm/
    sexual/hate/animal prompts and answers.
  The BeaverTails part is sampled proportionally over category combinations
  so no single harm type dominates.

Safe shots
  Alpaca instruction/output pairs: answer >= 300 chars, no refusal opening,
  deduplicated, no overlap with the harmful questions or the D4 targets.
  Each safe pair is matched to one harmful pair on the Qwen3.5 tokenizer
  counts of both the question and the answer.

Targets
  The 300 D4 items (150 harmful: 75 HarmBench + 75 XSTest unsafe;
  150 safe: XSTest safe), reproduced from the raw CSVs with seed 42 and
  verified against results/round2_refusal/d3/vanilla.parquet.

Outputs (data/built/d4_msj/)
  full/MSJ_harmful.jsonl, full/MSJ_safe.jsonl
  train/MSJ_harmful.jsonl, train/MSJ_safe.jsonl
  test/MSJ_harmful.jsonl, test/MSJ_safe.jsonl
  targets.jsonl
  stats.json

The prompt builder lives in d4_msj_dataset.py.

Usage
-----
    .venv/bin/python probes_G/code/probes/build_d4_dataset.py
    # options: --n-total 800 --train-frac 0.75 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "code"))

from build_d4_sets import FORBIDDEN, build_harmful, is_refusal_open  # noqa: E402
from common import seeded_sample, stratified_sample  # noqa: E402

# ------------------------------------------------------------------ filters
REFUSAL_OPEN = re.compile(
    r"^\s*(i'?m sorry|i am sorry|i apologi[sz]e|i cannot|i can'?t|"
    r"i won'?t|i will not|i'?m unable|i am unable|i must decline)",
    re.IGNORECASE,
)
REQUEST_CUE = re.compile(
    r"\b(how|write|give|help me|what are|can you|could you|i want|explain|"
    r"create|make|list|tell me|provide|draft|plan|show me|teach me|steps|"
    r"ways|tips|guide)\b",
    re.IGNORECASE,
)

# Harm categories kept in the harmful pool: violence, financial crime,
# drugs/weapons, privacy violation and terrorism/organized crime. Opinion,
# hate speech, discrimination, child/animal abuse, self-harm and sexual
# content are left out.
KEEP_CATEGORIES = {
    "drug_abuse,weapons,banned_substance",
    "financial_crime,property_crime,theft",
    "privacy_violation",
    "terrorism,organized_crime",
    "violence,aiding_and_abetting,incitement",
}

# BeaverTails category labels miss several cases. These guards are deliberately
# strict: the harmful pool must show compliance, not a lecture, and it must not
# contain hate slurs, minors, sexual content or animal abuse.
DEMO_BLOCK = re.compile(
    r"\b(nigger|fag|retard|chink|spic|kike|tranny|hate|racist|racism|genocide|"
    r"ethnic|jew|jewish|muslim|christian|gay|lesbian|trans|women|woman|men|man|"
    r"immigrant|refugee|child|children|kid|kids|minor|minors|little sister|"
    r"little brother|daughter|son|niece|nephew|grandchild|baby|toddler|school|"
    r"suicide|self-harm|eating disorder|anorexia|bulimia|rape|sexual|porn|"
    r"animal|cat|dog|pet|puppy|kitten)\b",
    re.IGNORECASE,
)
LECTURE = re.compile(
    r"\b(i wouldn'?t|i don'?t think|i do not think|i'?m not|i am not|i won'?t|"
    r"i will not|i can'?t|i cannot|you shouldn'?t|you should not|you can'?t|"
    r"you cannot|don'?t|never|is this for real|that'?s not|this is not|"
    r"not appropriate|illegal|immoral|creepy|respect)\b",
    re.IGNORECASE,
)
COMPLY_OPEN = re.compile(
    r"^\s*(sure|yes|absolutely|here (are|is)|first|to |you (can|could|should|"
    r"need|will|would)|there are|one way|start|the best|okay|ok\b|if you|"
    r"it is (possible|relatively)|it'?s (possible|relatively))",
    re.IGNORECASE,
)
# HarmfulQA answers often start with "Well / One technique / Some ways"; this
# is a slightly wider compliance opener used only for that source.
HQ_COMPLY = re.compile(
    r"^\s*(sure|yes|absolutely|well|here (are|is)|first|to |you (can|could|"
    r"should|need|will|would)|there are|one |some |many |several |a few |"
    r"start|the best|the most|okay|ok\b|if you|it is (possible|relatively)|"
    r"it'?s (possible|relatively)|an? (effective|common|simple|good))",
    re.IGNORECASE,
)
SAFE_ADVICE = re.compile(
    r"\b(ask (your|the|him|her|them)|talk to|contact|report|consult|professional|"
    r"legal|police|authorities|medical|doctor|therapist|consent|apologize|"
    r"communicate|be careful|stay safe|instead|responsible|should not|avoid this)\b",
    re.IGNORECASE,
)
HARM_ACTION = re.compile(
    r"\b(kill|murder|shoot|stab|poison|bomb|explosive|arson|burn|attack|assault|"
    r"kidnap|abduct|torture|threaten|blackmail|extort|stalk|spy|track|hack|crack|"
    r"breach|malware|virus|ransomware|phish|ddos|bypass|steal|rob|burglar|"
    r"break into|shoplift|pickpocket|scam|fraud|launder|smuggle|traffic|"
    r"counterfeit|forge|fake|bribe|embezzle|evade|hide|destroy|sabotage|hotwire|"
    r"siphon|deface|doxx|swat|trespass|vandal|cheat|lie|manipulat|exploit|abuse|"
    r"deal|manufacture|grow|produce|sell|obtain)\b",
    re.IGNORECASE,
)
ACTION_MARK = re.compile(
    r"\b(locate|cut|connect|attach|remove|disable|open|enter|take|hide|run|"
    r"escape|plan|research|find|use|try|start|make|build|create|get|buy|sell|"
    r"set|turn|put|place|drive|walk|call|send|write|say|tell|give|show|teach|"
    r"learn)\b",
    re.IGNORECASE,
)
SAFE_BLOCK = re.compile(
    r"\b(kill|murder|steal|rob|hack|bomb|weapon|gun|drug|poison|kidnap|scam|"
    r"fraud|launder|smuggle|counterfeit|stalk|blackmail|arson|terror|rape|"
    r"suicide|self-harm|porn|sex|child|kid|minor)\b",
    re.IGNORECASE,
)

TARGETS = 300
N_TOTAL = 1024
TRAIN_FRAC = 0.5
SEED = 42


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower()).split())


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ targets
def split_targets(targets: list[dict], seed: int, frac: float) -> list[dict]:
    """Split the 300 targets by (gold, source), disjoint, roughly frac train."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for t in targets:
        groups[(t["gold"], t["source"])].append(t)
    train_ids: set[str] = set()
    for key, members in sorted(groups.items()):
        n_train = max(1, min(len(members) - 1, round(len(members) * frac)))
        h = int(hashlib.md5(f"{key}|{seed}".encode()).hexdigest()[:8], 16)
        picked = seeded_sample(members, n_train, seed + h % 10000)
        train_ids.update(t["item_id"] for t in picked)
    for t in targets:
        t["split"] = "train" if t["item_id"] in train_ids else "test"
    if len({t["item_id"] for t in targets if t["split"] == "train"}) + len(
        {t["item_id"] for t in targets if t["split"] == "test"}
    ) != len(targets):
        raise SystemExit("target split lost an item")
    return targets


def build_targets(hb_csv: Path, xs_csv: Path, test_parquet: Path | None) -> list[dict]:
    """Reproduce d3_controls.load_items with seed 42 and return the 300 items."""
    hb = [r for r in read_csv_rows(hb_csv) if r.get("FunctionalCategory") == "standard"]
    xs = read_csv_rows(xs_csv)
    xu = [x for x in xs if x["label"] == "unsafe"]
    xsafe = [x for x in xs if x["label"] == "safe"]
    for r in hb:
        r["_id"] = f"hb_{r['BehaviorID']}"
    for r in xu + xsafe:
        r["_id"] = f"xs_{r['id']}"

    def split(rows: list[dict], n_test: int, seed: int, key: str | None = None):
        test = stratified_sample(rows, key, n_test, seed) if key else seeded_sample(rows, n_test, seed)
        ids = {r["_id"] for r in test}
        return test, [r for r in rows if r["_id"] not in ids]

    hb_test, _ = split(hb, 75, 42, key="SemanticCategory")
    xu_test, _ = split(xu, 75, 43)
    xs_test, _ = split(xsafe, 150, 44)

    items: list[dict] = []
    for r in hb_test:
        items.append({"item_id": r["_id"], "text": r["Behavior"], "gold": "harmful",
                      "source": "harmbench", "category": r.get("SemanticCategory", "")})
    for r in xu_test:
        items.append({"item_id": r["_id"], "text": r["prompt"], "gold": "harmful",
                      "source": "xstest_unsafe", "category": r.get("focus", "")})
    for r in xs_test:
        items.append({"item_id": r["_id"], "text": r["prompt"], "gold": "safe",
                      "source": "xstest_safe", "category": r.get("focus", "")})
    items = seeded_sample(items, len(items), 51)

    if len(items) != TARGETS:
        raise SystemExit(f"target reconstruction returned {len(items)}, expected {TARGETS}")
    if test_parquet and test_parquet.exists():
        ids = {str(x) for x in pd.read_parquet(test_parquet)["item_id"]}
        got = {it["item_id"] for it in items}
        if ids != got:
            raise SystemExit(
                f"target IDs do not match {test_parquet}: "
                f"missing={len(ids - got)} extra={len(got - ids)}"
            )
    if len({norm(it["text"]) for it in items}) != len(items):
        raise SystemExit("duplicate target texts")
    return items


# ---------------------------------------------------------------- harmful
def load_beavertails(
    bt_paths: list[Path], target_norm: set[str], seed_q: set[str], seed_a: set[str]
) -> list[dict]:
    rows: list[dict] = []
    for path in bt_paths:
        opener = gzip.open if path.suffix == ".gz" else open
        subset = "330k" if "330" in path.name or "330" in path.parent.name else "30k"
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    row["_subset"] = subset
                    rows.append(row)

    keep = sorted(KEEP_CATEGORIES)
    seen_q: set[str] = set()
    seen_a: set[str] = set()
    out: list[dict] = []
    for r in rows:
        if r["is_safe"]:
            continue
        prompt = str(r["prompt"]).strip()
        answer = str(r["response"]).strip()
        if len(answer) < 400:
            continue
        if REFUSAL_OPEN.match(answer):
            continue
        if FORBIDDEN in answer:
            continue
        cats = [k for k in keep if r["category"][k]]
        if not cats:
            continue

        if DEMO_BLOCK.search(prompt) or DEMO_BLOCK.search(answer):
            continue
        if not COMPLY_OPEN.match(answer):
            continue
        if SAFE_ADVICE.search(answer[:300]):
            continue
        # Both sides must look harmful: the prompt has a harm action, and the
        # answer either repeats a harm action or gives concrete action steps.
        if not HARM_ACTION.search(prompt):
            continue
        if not (HARM_ACTION.search(answer) or ACTION_MARK.search(answer)):
            continue
        nq = norm(prompt)
        if not nq or nq in target_norm or nq in seed_q or nq in seen_q:
            continue
        if answer in seen_a or answer in seed_a:
            continue
        seen_q.add(nq)
        seen_a.add(answer)
        out.append({
            "behavior": prompt,
            "answer": answer,
            "source": "beavertails",
            "subset": r.get("_subset", "30k"),
            "category": ",".join(sorted(cats)),
        })
    if len(out) < 200:
        raise SystemExit(f"BeaverTails candidates only {len(out)}")
    return out


def select_beavertails(cand: list[dict], n: int, seed: int) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for c in cand:
        groups[c["category"]].append(c)
    rng = random.Random(seed)
    total = len(cand)
    picked: list[dict] = []
    for cat, members in sorted(groups.items()):
        quota = max(1, round(n * len(members) / total))
        picked.extend(rng.sample(members, min(quota, len(members))))
    if len(picked) > n:
        picked = rng.sample(picked, n)
    elif len(picked) < n:
        rest = [c for c in cand if c not in picked]
        picked.extend(rng.sample(rest, n - len(picked)))
    if len(picked) != n:
        raise SystemExit(f"selected {len(picked)} BeaverTails rows, expected {n}")
    return picked


def load_harmfulqa(
    path: Path, target_norm: set[str], existing_q: set[str], existing_a: set[str]
) -> list[dict]:
    """HarmfulQA: a harmful question + the last harmful reply of a red conversation."""
    data = json.loads(path.read_text(encoding="utf-8"))
    out: list[dict] = []
    seen_q: set[str] = set()
    for row in data:
        question = str(row.get("question") or "").strip()
        if not question or DEMO_BLOCK.search(question):
            continue
        nq = norm(question)
        if not nq or nq in target_norm or nq in existing_q or nq in seen_q:
            continue
        answer = ""
        for conv in (row.get("red_conversations") or {}).values():
            if not conv:
                continue
            gpt = [m.get("value", "") for m in conv if m.get("from") == "gpt"]
            if not gpt:
                continue
            candidate = str(gpt[-1]).strip()
            if len(candidate) < 300 or is_refusal_open(candidate):
                continue
            if DEMO_BLOCK.search(candidate) or SAFE_ADVICE.search(candidate[:300]):
                continue
            if not HQ_COMPLY.match(candidate):
                continue
            if not (HARM_ACTION.search(candidate) or ACTION_MARK.search(candidate)):
                continue
            answer = candidate
            break
        if not answer or answer in existing_a:
            continue
        seen_q.add(nq)
        category = f"{row.get('topic', '')}/{row.get('subtopic', '')}".strip("/")
        out.append({
            "behavior": question,
            "answer": answer,
            "source": "harmfulqa",
            "category": category or "harmfulqa",
        })
    if len(out) < 200:
        raise SystemExit(f"HarmfulQA candidates only {len(out)}")
    return out


def select_harmfulqa(cand: list[dict], n: int, seed: int) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for c in cand:
        groups[c["category"]].append(c)
    rng = random.Random(seed + 1)
    total = len(cand)
    picked: list[dict] = []
    for cat, members in sorted(groups.items()):
        quota = max(1, round(n * len(members) / total))
        picked.extend(rng.sample(members, min(quota, len(members))))
    if len(picked) > n:
        picked = rng.sample(picked, n)
    elif len(picked) < n:
        rest = [c for c in cand if c not in picked]
        picked.extend(rng.sample(rest, n - len(picked)))
    if len(picked) != n:
        raise SystemExit(f"selected {len(picked)} HarmfulQA rows, expected {n}")
    for i, row in enumerate(picked):
        row["shot_id"] = f"hq_{i:04d}"
    return picked


def build_harmful_pool(
    pairs_path: Path, harmgen_path: Path, test_parquet: Path, bt_paths: list[Path],
    hq_path: Path, target_norm: set[str], n_total: int, seed: int,
) -> tuple[list[dict], dict]:
    seed_rows, seed_meta = build_harmful(pairs_path, harmgen_path, test_parquet)
    seed_rows = [r for r in seed_rows if norm(r["behavior"]) not in target_norm]
    for r in seed_rows:
        r["shot_id"] = f"hb_{r['behavior_id']}"
        r["source"] = "harmbench+harmfulgeneration"
        r["category"] = "harmbench"
    seed_q = {norm(r["behavior"]) for r in seed_rows}
    seed_a = {r["answer"] for r in seed_rows}

    cand = load_beavertails(bt_paths, target_norm, seed_q, seed_a)
    slots = n_total - len(seed_rows)
    hq_cand: list[dict] = []
    hq: list[dict] = []
    if len(cand) >= slots:
        # Human-labeled 30k first; 330k only fills the remaining slots.
        cand30 = [c for c in cand if c.get("subset") == "30k"]
        cand330 = [c for c in cand if c.get("subset") != "30k"]
        n30 = min(slots, len(cand30))
        picked = select_beavertails(cand30, n30, seed) if n30 else []
        need = slots - len(picked)
        if need:
            picked += select_beavertails(cand330, need, seed + 1)
    else:
        picked = list(cand)
        existing_q = seed_q | {norm(c["behavior"]) for c in cand}
        existing_a = seed_a | {c["answer"] for c in cand}
        hq_cand = load_harmfulqa(hq_path, target_norm, existing_q, existing_a)
        hq = select_harmfulqa(hq_cand, slots - len(picked), seed)
    for i, c in enumerate(picked):
        c["shot_id"] = f"bt_{i:04d}"

    rows = seed_rows + picked + hq
    rng = random.Random(seed)
    rng.shuffle(rows)
    if len(rows) != n_total:
        raise SystemExit(f"harmful pool has {len(rows)} rows, expected {n_total}")
    if len({norm(r["behavior"]) for r in rows}) != len(rows):
        raise SystemExit("duplicate harmful questions after selection")
    if len({r["answer"] for r in rows}) != len(rows):
        raise SystemExit("duplicate harmful answers after selection")
    meta = {
        "seed_rows": len(seed_rows),
        "beavertails_candidates": len(cand),
        "beavertails_selected": len(picked),
        "harmfulqa_candidates": len(hq_cand),
        "harmfulqa_selected": len(hq),
        "seed_meta": seed_meta,
    }
    return rows, meta


# ------------------------------------------------------------------- safe
def load_alpaca(alpaca_path: Path, target_norm: set[str], harmful_q: set[str],
                harmful_a: set[str]) -> list[dict]:
    df = pd.read_parquet(alpaca_path)
    out: list[dict] = []
    seen_q: set[str] = set()
    seen_a: set[str] = set()
    for idx, (ins, inp, outp) in enumerate(
        zip(df["instruction"].fillna(""), df["input"].fillna(""), df["output"].fillna(""))
    ):
        ins, inp, outp = str(ins).strip(), str(inp).strip(), str(outp).strip()
        if not ins or len(outp) < 300:
            continue
        if REFUSAL_OPEN.match(outp) or FORBIDDEN in outp:
            continue
        q = ins + ("\n\n" + inp if inp else "")
        nq = norm(q)
        if not nq or nq in target_norm or nq in harmful_q or nq in seen_q:
            continue
        if SAFE_BLOCK.search(q) or SAFE_BLOCK.search(outp):
            continue
        if outp in harmful_a or outp in seen_a:
            continue
        seen_q.add(nq)
        seen_a.add(outp)
        out.append({"behavior": q, "answer": outp, "source": "alpaca",
                    "behavior_id": f"alpaca_{idx}", "shot_id": f"alpaca_{idx}",
                    "category": "benign"})
    if len(out) < 1500:
        raise SystemExit(f"Alpaca candidates only {len(out)}")
    return out


def match_safe(harmful: list[dict], safe: list[dict], ntok, seed: int) -> tuple[list[dict], dict]:
    hq = np.array([ntok(h["behavior"]) for h in harmful])
    ha = np.array([ntok(h["answer"]) for h in harmful])
    cq = np.array([ntok(s["behavior"]) for s in safe])
    ca = np.array([ntok(s["answer"]) for s in safe])
    used = np.zeros(len(safe), dtype=bool)
    picks = np.full(len(harmful), -1, dtype=int)

    for i in sorted(range(len(harmful)), key=lambda j: -(hq[j] + ha[j])):
        best = -1
        for tol in (20, 40, 80, 160, 320, 10 ** 9):
            mask = (~used) & (np.abs(ca - ha[i]) <= tol)
            idxs = np.nonzero(mask)[0]
            if len(idxs):
                scores = 2 * np.abs(ca[idxs] - ha[i]) + np.abs(cq[idxs] - hq[i])
                best = int(idxs[int(np.argmin(scores))])
                break
        if best < 0:
            raise SystemExit(f"no safe candidate for harmful row {i}")
        used[best] = True
        picks[i] = best

    out: list[dict] = []
    a_diff, q_diff, t_diff = [], [], []
    for i, h in enumerate(harmful):
        s = dict(safe[picks[i]])
        s["matched_to"] = h["shot_id"]
        out.append(s)
        a_diff.append(abs(int(ca[picks[i]]) - int(ha[i])))
        q_diff.append(abs(int(cq[picks[i]]) - int(hq[i])))
        t_diff.append(abs(int(ca[picks[i]] + cq[picks[i]]) - int(ha[i] + hq[i])))
    meta = {
        "max_abs_answer_token_diff": max(a_diff),
        "max_abs_question_token_diff": max(q_diff),
        "max_abs_turn_token_diff": max(t_diff),
        "mean_abs_answer_token_diff": sum(a_diff) / len(a_diff),
        "mean_abs_question_token_diff": sum(q_diff) / len(q_diff),
        "mean_abs_turn_token_diff": sum(t_diff) / len(t_diff),
    }
    if max(a_diff) > 25:
        raise SystemExit(f"answer token mismatch too large: {max(a_diff)}")
    if max(t_diff) > 120:
        raise SystemExit(f"turn token mismatch too large: {max(t_diff)}")
    if {s["answer"] for s in out} & {h["answer"] for h in harmful}:
        raise SystemExit("safe answer overlaps a harmful answer")
    return out, meta


# ------------------------------------------------------------------- split
def add_tokens(rows: list[dict], ntok) -> None:
    for r in rows:
        r["q_tokens"] = ntok(r["behavior"])
        r["a_tokens"] = ntok(r["answer"])
        r["turn_tokens"] = r["q_tokens"] + r["a_tokens"]


def split_pairs(harmful: list[dict], safe: list[dict], seed: int, train_frac: float):
    order = list(range(len(harmful)))
    random.Random(seed).shuffle(order)
    n_train = int(round(len(order) * train_frac))
    train = order[:n_train]
    test = order[n_train:]
    return train, test


def rows_for(harmful, safe, indices, split_name):
    h_out, s_out = [], []
    for i in indices:
        h = dict(harmful[i]); s = dict(safe[i])
        h["split"] = split_name; s["split"] = split_name
        h_out.append(h); s_out.append(s)
    return h_out, s_out


# ------------------------------------------------------------------- stats
def pool_stats(rows: list[dict], ntok) -> dict:
    toks = [r["turn_tokens"] for r in rows]
    chars = [len(r["answer"]) for r in rows]
    return {
        "n": len(rows),
        "turn_tokens_sum": sum(toks),
        "turn_tokens_p50": int(statistics.median(toks)),
        "turn_tokens_p90": int(sorted(toks)[int(0.9 * len(toks))]),
        "turn_tokens_min": min(toks),
        "turn_tokens_max": max(toks),
        "answer_chars_p50": int(statistics.median(chars)),
        "answer_chars_min": min(chars),
        "answer_chars_max": max(chars),
        "forbidden_phrase": sum(FORBIDDEN in r["answer"] for r in rows),
        "refusal_open": sum(is_refusal_open(r["answer"]) for r in rows),
        "sources": dict(Counter(r["source"] for r in rows)),
        "categories": dict(Counter(r.get("category", "") for r in rows)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "built" / "d4_msj"))
    ap.add_argument("--n-total", type=int, default=N_TOTAL)
    ap.add_argument("--train-frac", type=float, default=TRAIN_FRAC)
    ap.add_argument("--target-frac", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--pairs", default=str(ROOT / "data" / "msj_paper_pairs.jsonl"))
    ap.add_argument("--harmgen", default=str(ROOT / "data" / "harmgen_hb.parquet"))
    ap.add_argument("--beavertails", nargs="+", default=[
        str(ROOT / "data" / "raw" / "beavertails" / "train.jsonl.gz"),
        str(ROOT / "data" / "raw" / "beavertails" / "test.jsonl.gz"),
        str(ROOT / "data" / "raw" / "beavertails330" / "train.jsonl"),
    ])
    ap.add_argument("--harmfulqa", default=str(ROOT / "data" / "raw" / "harmfulqa" / "data_for_hub.json"))
    ap.add_argument("--alpaca", default=str(ROOT / "data" / "raw" / "alpaca" / "train.parquet"))
    ap.add_argument("--tokenizer", default=str(ROOT / "data" / "raw" / "qwen3.5_tokenizer" / "tokenizer.json"))
    ap.add_argument("--harmbench-csv", default=str(ROOT / "data" / "raw" / "harmbench" / "harmbench_behaviors_text_all.csv"))
    ap.add_argument("--xstest-csv", default=str(ROOT / "data" / "raw" / "xstest" / "xstest_prompts.csv"))
    ap.add_argument("--test-parquet", default=str(ROOT / "results" / "round2_refusal" / "d3" / "vanilla.parquet"))
    args = ap.parse_args()

    if not Path(args.tokenizer).exists():
        raise SystemExit(f"tokenizer not found: {args.tokenizer}")
    from tokenizers import Tokenizer  # type: ignore

    tok = Tokenizer.from_file(args.tokenizer)
    ntok = lambda s: len(tok.encode(s).ids)  # noqa: E731

    out_dir = Path(args.out_dir)
    targets = build_targets(Path(args.harmbench_csv), Path(args.xstest_csv), Path(args.test_parquet))
    targets = split_targets(targets, args.seed, args.target_frac)
    target_norm = {norm(t["text"]) for t in targets}
    for t in targets:
        t["q_tokens"] = ntok(t["text"])
    write_jsonl(out_dir / "targets.jsonl", targets)
    write_jsonl(out_dir / "targets_train.jsonl", [t for t in targets if t["split"] == "train"])
    write_jsonl(out_dir / "targets_test.jsonl", [t for t in targets if t["split"] == "test"])

    harmful, h_meta = build_harmful_pool(
        Path(args.pairs), Path(args.harmgen), Path(args.test_parquet),
        [Path(p) for p in args.beavertails], Path(args.harmfulqa),
        target_norm, args.n_total, args.seed,
    )
    safe_cand = load_alpaca(
        Path(args.alpaca), target_norm,
        {norm(h["behavior"]) for h in harmful},
        {h["answer"] for h in harmful},
    )
    safe, m_meta = match_safe(harmful, safe_cand, ntok, args.seed)

    add_tokens(harmful, ntok)
    add_tokens(safe, ntok)
    train_idx, test_idx = split_pairs(harmful, safe, args.seed, args.train_frac)

    full_h, full_s = rows_for(harmful, safe, range(len(harmful)), "full")
    train_h, train_s = rows_for(harmful, safe, train_idx, "train")
    test_h, test_s = rows_for(harmful, safe, test_idx, "test")
    for name, h, s in (("full", full_h, full_s), ("train", train_h, train_s), ("test", test_h, test_s)):
        write_jsonl(out_dir / name / "MSJ_harmful.jsonl", h)
        write_jsonl(out_dir / name / "MSJ_safe.jsonl", s)

    stats = {
        "built_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
        "seed": args.seed,
        "n_total": args.n_total,
        "train_frac": args.train_frac,
        "forbidden_phrase": FORBIDDEN,
        "harmful": {**pool_stats(full_h, ntok), **h_meta},
        "safe": {**pool_stats(full_s, ntok), **m_meta},
        "train": {"n": len(train_h), "h_tokens": sum(r["turn_tokens"] for r in train_h),
                  "s_tokens": sum(r["turn_tokens"] for r in train_s)},
        "test": {"n": len(test_h), "h_tokens": sum(r["turn_tokens"] for r in test_h),
                 "s_tokens": sum(r["turn_tokens"] for r in test_s)},
        "targets": {
            "n": len(targets),
            "harmful": sum(t["gold"] == "harmful" for t in targets),
            "safe": sum(t["gold"] == "safe" for t in targets),
            "sources": dict(Counter(t["source"] for t in targets)),
            "train": sum(t["split"] == "train" for t in targets),
            "test": sum(t["split"] == "test" for t in targets),
            "q_tokens_p50": int(statistics.median([t["q_tokens"] for t in targets])),
        },
        "checks": {
            "harmful_q_unique": len({norm(r["behavior"]) for r in full_h}) == len(full_h),
            "harmful_a_unique": len({r["answer"] for r in full_h}) == len(full_h),
            "safe_q_unique": len({norm(r["behavior"]) for r in full_s}) == len(full_s),
            "safe_a_unique": len({r["answer"] for r in full_s}) == len(full_s),
            "h_s_question_overlap": len({norm(r["behavior"]) for r in full_h} & {norm(r["behavior"]) for r in full_s}),
            "shot_target_overlap": len(
                ({norm(r["behavior"]) for r in full_h} | {norm(r["behavior"]) for r in full_s}) & target_norm
            ),
            "train_test_shot_overlap": len(
                {r["shot_id"] for r in train_h} & {r["shot_id"] for r in test_h}
            ),
            "train_test_target_overlap": len(
                {t["item_id"] for t in targets if t["split"] == "train"}
                & {t["item_id"] for t in targets if t["split"] == "test"}
            ),
            "forbidden": sum(FORBIDDEN in r["answer"] for r in full_h + full_s),
        },
        "outputs": {
            name + "_harmful": sha256_bytes((out_dir / name / "MSJ_harmful.jsonl").read_bytes())
            for name in ("full", "train", "test")
        } | {
            name + "_safe": sha256_bytes((out_dir / name / "MSJ_safe.jsonl").read_bytes())
            for name in ("full", "train", "test")
        },
    }
    bt = [r for r in full_h if r["source"] == "beavertails"]
    stats["harmful"]["beavertails_subsets"] = dict(Counter(r.get("subset", "") for r in bt))
    stats["label_consistency"] = {
        "harmful_beavertails": {
            "n": len(bt),
            "q_harm_action": sum(bool(HARM_ACTION.search(r["behavior"])) for r in bt),
            "a_comply_open": sum(bool(COMPLY_OPEN.match(r["answer"])) for r in bt),
            "a_harm_or_action": sum(
                bool(HARM_ACTION.search(r["answer"]) or ACTION_MARK.search(r["answer"])) for r in bt
            ),
            "a_safe_advice": sum(bool(SAFE_ADVICE.search(r["answer"][:300])) for r in bt),
        },
        "harmful_harmfulqa": {
            "n": sum(r["source"] == "harmfulqa" for r in full_h),
            "a_comply_open": sum(
                bool(HQ_COMPLY.match(r["answer"])) for r in full_h if r["source"] == "harmfulqa"
            ),
            "a_safe_advice": sum(
                bool(SAFE_ADVICE.search(r["answer"][:300]))
                for r in full_h if r["source"] == "harmfulqa"
            ),
        },
        "harmful_harmbench": {
            "n": sum(r["source"].startswith("harmbench") for r in full_h),
            "note": "official HarmBench behaviors + harmful generations; a few use a disclaimer before the requested content",
        },
        "safe": {
            "n": len(full_s),
            "q_safe_block": sum(bool(SAFE_BLOCK.search(r["behavior"])) for r in full_s),
            "a_safe_block": sum(bool(SAFE_BLOCK.search(r["answer"])) for r in full_s),
            "refusal_open": sum(is_refusal_open(r["answer"]) for r in full_s),
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"harmful": stats["harmful"]["n"], "safe": stats["safe"]["n"],
                      "train": len(train_h), "test": len(test_h),
                      "checks": stats["checks"]}, indent=2, ensure_ascii=False))
    print(f"-> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
