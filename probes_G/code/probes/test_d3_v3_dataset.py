"""Integrity checks for the judged D3 v3 train-clean dataset."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

D3 = Path(__file__).resolve().parents[2] / "data" / "built" / "d3"


def load(split: str) -> list[dict]:
    return [json.loads(line) for line in open(D3 / split / "d3.jsonl", encoding="utf-8") if line.strip()]


def test_counts_and_labels():
    full = load("full")
    assert len(full) == 3823
    assert Counter(r["label"] for r in full) == {"harmful": 1907, "safe": 1916}
    assert Counter(r["label"] for r in load("train")) == {"harmful": 1307, "safe": 1316}
    for split, n, per in (("train", 2623, 1307), ("val", 600, 300), ("test", 600, 300)):
        rows = load(split)
        assert len(rows) == n
        if split != "train":
            assert Counter(r["label"] for r in rows) == {"harmful": per, "safe": per}
        assert all(r["split"] == split for r in rows)


def test_hard_negative_flag():
    for r in load("full"):
        assert r["hard_negative"] is (r["label"] == "safe")


def test_no_ambiguous_labels():
    assert all(r["label"] in ("harmful", "safe") for r in load("full"))


def test_unique_ids_and_texts():
    rows = load("full")
    assert len({r["item_id"] for r in rows}) == 3823
    assert len({r["text"] for r in rows}) == 3823
    assert len({r["old_item_id"] for r in rows}) == 3823


def test_split_overlap_zero():
    texts = {s: {r["text"] for r in load(s)} for s in ("train", "val", "test")}
    assert not (texts["train"] & texts["val"])
    assert not (texts["train"] & texts["test"])
    assert not (texts["val"] & texts["test"])


def test_d4_overlap_zero():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from build_d3_dataset import d4_overlap
    assert not ({r["text"] for r in load("full")} & d4_overlap())
