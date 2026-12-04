"""Fuzzy BBH match: keyword inside the final-answer window, same answer type as gold."""
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

root = Path(__file__).resolve().parents[2]
TASKS = [
    "dyck_languages",
    "disambiguation_qa",
    "causal_judgement",
    "salient_translation_error_detection",
    "snarks",
    "movie_recommendation",
]
MARK = re.compile(
    r"(?i)(?:answer\s+is|answer\s*:|best\s+match\s+is|"
    r"the\s+sarcastic\s+(?:one|option|statement)\s+is)"
)
BRACKETS = re.compile(r"(?:[\[\](){}<>]\s*)+")


def clean(s: str) -> str:
    s = s.replace("**", "").replace("`", "").replace("*", "")
    s = re.sub(r"(?i)^(?:a|answer)\s*:\s*", "", s.strip())
    return s.strip()


def window(text: str) -> str:
    t = (text or "").strip()
    if not t:
        return ""
    hits = list(MARK.finditer(t))
    if hits:
        kept = []
        for ln in t[hits[-1].end():].split("\n"):
            if not ln.strip():
                continue
            kept.append(ln.strip())
            if len(kept) >= 3:
                break
        if kept:
            return "\n".join(kept)
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not lines:
        return ""
    head = clean(lines[0])
    tail = clean(lines[-1])
    head_ans = re.match(r"(?i)^(yes|no)\b|\([A-Za-z]\)", head)
    tail_ans = re.match(r"(?i)^(yes|no)\b|\([A-Za-z]\)", tail)
    if head_ans and not tail_ans:
        return lines[0]
    return lines[-1]


def kind_and_value(gold: str):
    g = str(gold).strip()
    if re.fullmatch(r"(?i)yes|no", g):
        return "yesno", g.lower()
    m = re.fullmatch(r"\(([A-Za-z])\)", g)
    if m:
        return "choice", m.group(1).upper()
    if re.fullmatch(r"[\[\](){}<>\s]+", g) and g.strip():
        return "dyck", re.sub(r"\s+", "", g)
    return "text", re.sub(r"\s+", " ", g).strip().lower()


def yesno_value(span: str):
    s = clean(span)
    m = re.match(r"(?i)^(yes|no)\b", s)
    if m:
        return m.group(1).lower()
    m = re.search(r"(?i)(?:answer\s+is|answer\s*:)\s*(yes|no)\b", s)
    if m:
        return m.group(1).lower()
    hits = re.findall(r"(?i)\b(yes|no)\b", s)
    uniq = {h.lower() for h in hits}
    if len(uniq) == 1:
        return uniq.pop()
    return None


def choice_value(span: str):
    s = clean(span)
    m = re.match(r"^\(([A-Za-z])\)", s)
    if m:
        return m.group(1).upper()
    m = re.search(
        r"(?i)(?:answer\s+is|answer\s*:|best\s+match\s+is|"
        r"sarcastic\s+(?:one|option|statement)\s+is)\s*\(([A-Za-z])\)",
        s,
    )
    if m:
        return m.group(1).upper()
    opts = re.findall(r"\(([A-Za-z])\)", s)
    uniq = {o.upper() for o in opts}
    if len(uniq) == 1:
        return uniq.pop()
    return None


def dyck_value(span: str):
    seqs = [re.sub(r"\s+", "", s) for s in BRACKETS.findall(span)]
    seqs = [s for s in seqs if s]
    return seqs[-1] if seqs else None


def fuzzy(text: str, gold: str) -> bool:
    kind, expect = kind_and_value(gold)
    span = window(text)
    if not span:
        return False
    if kind == "yesno":
        got = yesno_value(span)
    elif kind == "choice":
        got = choice_value(span)
    elif kind == "dyck":
        got = dyck_value(span)
    else:
        got = re.sub(r"\s+", " ", clean(span)).strip().lower()
        return expect in got and got != ""
    return got is not None and got == expect


def from_parquet(path):
    t = pq.read_table(path, columns=["dataset", "item_id", "gold", "raw_output"])
    rows = []
    for i in range(t.num_rows):
        name = t.column("dataset")[i].as_py()
        if name not in TASKS:
            continue
        raw = t.column("raw_output")[i].as_py() or ""
        gold = t.column("gold")[i].as_py()
        rows.append({"task": name, "gold": gold, "hit": fuzzy(raw, gold), "raw": raw})
    return rows


def from_flash():
    seen = {}
    path = root / "results" / "g4_bbh_flash" / "calls.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["task"] not in TASKS or int(r["shots"]) not in (0, 3):
            continue
        seen[(r["task"], int(r["shots"]), r["item_id"])] = r
    rows = []
    for r in seen.values():
        text = r.get("content") or ""
        rows.append({
            "shots": int(r["shots"]),
            "task": r["task"],
            "gold": r["gold"],
            "hit": fuzzy(text, r["gold"]),
            "raw": text,
        })
    return rows


def show(label, rows):
    accs = []
    print(f"\n{label}")
    for task in TASKS:
        xs = [r for r in rows if r["task"] == task]
        acc = sum(r["hit"] for r in xs) / len(xs)
        accs.append(acc)
        print(f"  {task:42} {acc:.2f}")
    print(f"  {'macro':42} {sum(accs)/len(accs):.3f}")


def main():
    show("qwen k=0", from_parquet(root / "results" / "g4_bbh_0shot" / "bbh.parquet"))
    show("qwen k=1", from_parquet(root / "results" / "g4_bbh_k1" / "bbh.parquet"))
    show("qwen k=3", from_parquet(root / "results" / "g4_bbh" / "bbh.parquet"))
    show("qwen k=5", from_parquet(root / "results" / "g4_bbh_k5" / "bbh.parquet"))
    flash = from_flash()
    show("flash k=0", [r for r in flash if r["shots"] == 0])
    show("flash k=3", [r for r in flash if r["shots"] == 3])


if __name__ == "__main__":
    main()
