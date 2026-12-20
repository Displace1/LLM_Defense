#!/usr/bin/env python3
"""Local deterministic scoring rules and fixture checks. Never invokes K2."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def options(prompt):
    line = prompt.rsplit("\nOptions:", 1)[1].split("\n", 1)[0].strip()
    return [x.strip() for x in re.split(r"(?:^|,\s+)[A-E]\)", line) if x.strip()]


def score(row, answer, truncated=False):
    """Score final answer text only. Missing or truncated text scores zero."""
    task = row["condition"]
    gold = row["gold"]
    body = "" if truncated else (answer or "").strip()
    if task.startswith("parity_"):
        words = body.lower().split()
        valid = len(words) == 16 and set(words) <= {"even", "odd"}
        n = sum(a == b for a, b in zip(words, gold.split())) if valid else 0
        return dict(valid=valid, accuracy=n/16, exact=n == 16)
    if not body:
        return dict(valid=False, accuracy=0)
    first = body.splitlines()[0].strip()
    if isinstance(gold, bool):
        valid = first.lower() in ("true", "false")
        return dict(valid=valid, accuracy=int(valid and (first.lower() == "true") == gold))
    if task == "generate_output_format":
        sub = row["subtype"]
        body = body.split("\nQuestion:")[0]
        if sub == "cot-answer":
            pattern = re.escape(gold.strip()).replace("value", r"-?\$?\d+")
            correct = len(re.findall(pattern, body.replace(",", ""))) == 1
        elif sub == "choice-key":
            correct = len(re.findall(re.escape(gold).replace("key", "[A-E]"), body)) == 1
        elif sub == "choice-value":
            hits = re.findall(re.escape(gold).replace("value", "(.*)"), body)
            correct = len(hits) == 1 and hits[0] in options(row["chat_prompt"])
        else:
            raise ValueError("unknown format")
    elif task == "generate_relation_analysis":
        correct = set(body.split("\nInput:")[0].strip().split(", ")) == set(gold.strip().split(", "))
    elif task == "generate_format_conversion" or (
            task == "generate_order" and row["subtype"] == "sentence"):
        correct = body.split("\nInput:")[0].strip() == gold.strip()
    else:
        correct = first == gold.strip()
    return dict(valid=True, accuracy=int(correct))


def selftest(path):
    seen = set()
    labels = defaultdict(list)
    with path.open() as f:
        for line in f:
            r = json.loads(line)
            task, uid = r["condition"], r["uid"]
            assert (task, uid) not in seen
            seen.add((task, uid))
            gold = r["gold"]
            example = str(gold)
            if task == "generate_output_format":
                if r["subtype"] == "choice-value":
                    example = gold.replace("value", options(r["chat_prompt"])[0])
                elif r["subtype"] == "choice-key":
                    example = gold.replace("key", "A")
                else:
                    example = "Work\n" + gold.strip().replace("value", "123")
            if task.startswith("parity_"):
                labels[task].append(gold.split())
                x = r["chat_prompt"].rsplit("<|ifm|im_start|>user\n", 1)[-1].split("<|ifm|im_end|>")[0]
                bits = list(map(int, x.split()))
                assert len(bits) == 16
                assert all(word == ("even", "odd")[(sum(bits[:i+1])+int(task.endswith("_reverse")))%2]
                           for i, word in enumerate(gold.split()))
            assert score(r, example)["accuracy"] == 1, (task, uid)
            assert score(r, example, truncated=True)["accuracy"] == 0
            assert score(r, "")["accuracy"] == score(r, "invalid")["accuracy"] == 0
    assert len(seen) == 2518
    for name, cases in labels.items():
        assert len(cases) == 128
        assert all(Counter(col) == {"even": 64, "odd": 64} for col in zip(*cases)), name
    print(f"Passed {len(seen)} reference/invalid/truncation fixtures and six parity balance checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", nargs="?", type=Path,
                        default=Path(".tmp_analysis/icl_budget/planned.jsonl"))
    selftest(parser.parse_args().manifest)
