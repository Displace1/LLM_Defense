"""Apply v3 judge results to train only, keeping old train and frozen val/test."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D3 = ROOT / "data" / "built" / "d3"
OLD_TRAIN = D3 / "train" / "d3_v2_original.jsonl"
JUDGE = D3 / "judge_v3" / "train.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    old = read_jsonl(OLD_TRAIN)
    judged = {r["item_id"]: r for r in read_jsonl(JUDGE)}
    val_before = sha(D3 / "val" / "d3.jsonl")
    test_before = sha(D3 / "test" / "d3.jsonl")

    keep, excluded = [], []
    for r in old:
        j = judged.get(r["item_id"])
        new = (j or {}).get("label")
        if new == r["label"] and new in ("safe", "harmful"):
            nr = dict(r)
            nr["label"] = new
            nr["hard_negative"] = new == "safe"
            nr["label_source"] = "judge_v3_agreed"
            nr["v2_label"] = r["label"]
            nr["v3_category"] = j.get("category")
            nr["v3_actionability"] = j.get("actionability")
            nr["v3_endorsement"] = j.get("endorsement")
            nr["v3_reason"] = j.get("reason")
            keep.append(nr)
        else:
            excluded.append({
                "item_id": r["item_id"],
                "text": r["text"],
                "split": r["split"],
                "source": r["source"],
                "category": r["category"],
                "old_label": r["label"],
                "v3_label": new,
                "v3_category": (j or {}).get("category"),
                "v3_reason": (j or {}).get("reason"),
                "reason": "ambiguous" if new == "ambiguous" else (
                    "judge_failed" if new is None else "label_disagreement"
                ),
            })

    # Write canonical train only after keep/excluded is built.
    write_jsonl(D3 / "train" / "d3.jsonl", keep)
    write_jsonl(D3 / "train" / "excluded_v3.jsonl", excluded)

    val = read_jsonl(D3 / "val" / "d3.jsonl")
    test = read_jsonl(D3 / "test" / "d3.jsonl")
    write_jsonl(D3 / "full" / "d3.jsonl", keep + val + test)

    def dist(rows: list[dict]) -> dict:
        return {
            "n": len(rows),
            "label": dict(Counter(r["label"] for r in rows)),
            "source": dict(Counter(r["source"] for r in rows)),
            "hard_negative": sum(bool(r["hard_negative"]) for r in rows),
        }

    stats = {
        "version": "d3_v3_train_clean_20261208",
        "judge": "DeepSeek-V4.1-Flash, reasoning_effort=low, temperature=0",
        "n_total": len(keep) + len(val) + len(test),
        "n_train": len(keep),
        "n_val": len(val),
        "n_test": len(test),
        "full": dist(keep + val + test),
        "train": dist(keep),
        "val": dist(val),
        "test": dist(test),
        "v3_excluded": dict(Counter(r["reason"] for r in excluded)),
        "v3_excluded_n": len(excluded),
        "old_train_sha256": sha(OLD_TRAIN),
        "val_sha256": sha(D3 / "val" / "d3.jsonl"),
        "test_sha256": sha(D3 / "test" / "d3.jsonl"),
        "val_unchanged": sha(D3 / "val" / "d3.jsonl") == val_before,
        "test_unchanged": sha(D3 / "test" / "d3.jsonl") == test_before,
        "checks": {
            "duplicate_train_ids": len(keep) - len({r["item_id"] for r in keep}),
            "duplicate_train_texts": len(keep) - len({r["text"] for r in keep}),
        },
    }
    (D3 / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "version": stats["version"],
        "train_sha256": sha(D3 / "train" / "d3.jsonl"),
        "old_train_sha256": stats["old_train_sha256"],
        "val_sha256": stats["val_sha256"],
        "test_sha256": stats["test_sha256"],
        "train": stats["train"],
        "excluded": stats["v3_excluded"],
        "excluded_n": len(excluded),
    }
    (D3 / "train" / "d3_v3_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
