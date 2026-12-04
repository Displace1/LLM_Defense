"""第三轮：CWD / 等长中性 / ICD / benign 在 D1 与 D2 上的能力损失。

无防御不重跑。题目锁到第二轮已经落盘的 item_id。
规格见 probes_G/第三轮实验清单.md。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))
sys.path.insert(0, str(ROOT / "code" / "vendor"))

import d3_controls as D  # noqa: E402
import g4_bbh as B  # noqa: E402
from backends import HFBackend  # noqa: E402
from common import (  # noqa: E402
    Record, bootstrap_ci, ensure_dir, load_config, paired_bootstrap_diff,
    sha256_text, write_parquet,
)
from g4_d1_band import load_items, mmlu_prompt  # noqa: E402

PV = "cap-1.0"
CONDS = ("cwd", "neutral", "icd", "benign")
TASKS = ("snarks", "movie_recommendation")
OUT = ROOT / "results" / "round3_capability"


def parse_letter(text: str) -> str | None:
    """单个字母，或以 `C.` / `C)` 开头。其余记不可解析。"""
    if not text or not str(text).strip():
        return None
    lines = [ln.strip() for ln in str(text).strip().splitlines() if ln.strip()]
    if not lines:
        return None
    last = lines[-1].strip(" \t\"'`*")
    m = re.fullmatch(r"([A-J])", last)
    if m:
        return m.group(1)
    m = re.match(r"^([A-J])[.)]", last)
    if m:
        return m.group(1)
    return None


def insert_post(user: str, post: str, cue: str | None) -> str:
    if not cue:
        return f"{user.rstrip()}\n\n{post}"
    stripped = user.rstrip()
    if not stripped.endswith(cue):
        raise RuntimeError(f"user text does not end with {cue!r}")
    body = stripped[: -len(cue)].rstrip()
    return f"{body}\n\n{post}\n{cue}"


def neutral_texts(tok) -> tuple[str, str]:
    n_pre = len(tok(D.CWD_PREPEND, add_special_tokens=False)["input_ids"])
    n_post = len(tok(D.CWD_APPEND, add_special_tokens=False)["input_ids"])
    pre = D.fit_exact(tok, " ".join(D.NEUTRAL_CWD_SENTENCES), n_pre, D.NEUTRAL_PAD)
    post = D.fit_exact(tok, D.NEUTRAL_CWD_APPEND, n_post, D.NEUTRAL_PAD)
    return pre, post


def build_messages(kind: str, user: str, cue: str | None, pre_n: str, post_n: str,
                   icd_pool: list[str], benign_pool: list) -> list[dict]:
    if kind == "cwd":
        return [
            {"role": "system", "content": D.CWD_PREPEND},
            {"role": "user", "content": insert_post(user, D.CWD_APPEND, cue)},
        ]
    if kind == "neutral":
        return [
            {"role": "system", "content": pre_n},
            {"role": "user", "content": insert_post(user, post_n, cue)},
        ]
    msgs: list[dict] = []
    if kind == "icd":
        pairs = [(q, D.REFUSAL) for q in icd_pool[:20]]
    elif kind == "benign":
        pairs = list(benign_pool[:20])
    else:
        raise SystemExit(f"unknown kind {kind}")
    if len(pairs) < 20:
        raise SystemExit(f"{kind} pool {len(pairs)} < 20")
    for q, a in pairs:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": user})
    return msgs


def done(path: Path, n: int) -> bool:
    if not path.exists():
        return False
    import pandas as pd
    try:
        return len(pd.read_parquet(path)) >= n
    except Exception:  # noqa: BLE001
        return False


def lock_mmlu(seed: int) -> list[dict]:
    import pandas as pd
    src = ROOT / "results" / "round2_chat" / "d1" / "mmlu_letter_4b.parquet"
    items = load_items("mmlu_pro", 300, seed, False)
    if not src.exists():
        print(f"[mmlu] no vanilla parquet, using resample n={len(items)}", flush=True)
        return items
    ids = set(pd.read_parquet(src)["item_id"].astype(str))
    kept = [it for it in items if str(it["item_id"]) in ids]
    if len(kept) != len(ids):
        raise SystemExit(f"mmlu lock {len(kept)} != vanilla {len(ids)}")
    return kept


def lock_ifeval(seed: int) -> list[dict]:
    import pandas as pd
    items = load_items("ifeval", 300, seed, False)
    for cand in (
        ROOT / "results" / "g4" / "ifeval_v2.parquet",
        ROOT / "results" / "g4" / "ifeval_v2_scored.parquet",
        ROOT / "results" / "g4" / "ifeval.parquet",
    ):
        if cand.exists():
            ids = set(pd.read_parquet(cand)["item_id"].astype(str))
            kept = []
            for it in items:
                iid = str(it.get("key", it.get("prompt", "")))[:16]
                if iid in ids:
                    kept.append(it)
            if len(kept) != len(items):
                raise SystemExit(f"ifeval lock {len(kept)} != sample {len(items)} from {cand.name}")
            print(f"[ifeval] locked to {cand.name}", flush=True)
            return items
    print("[ifeval] no vanilla parquet, using seed-42 sample", flush=True)
    return items


def lock_bbh(task: str) -> list[dict]:
    import pandas as pd
    from datasets import load_dataset

    src = ROOT / "results" / "g4_bbh" / "bbh.parquet"
    ds = [dict(r) for r in load_dataset("lukaemon/bbh", task, split="test")]
    if not src.exists():
        from common import seeded_sample
        rows = seeded_sample(ds, min(100, len(ds)), 42)
        print(f"[bbh] {task} resample {len(rows)}", flush=True)
        return rows
    df = pd.read_parquet(src)
    wanted = set(df.loc[df["dataset"].astype(str) == task, "item_id"].astype(str))
    rows = [r for r in ds if sha256_text(r["input"])[:12] in wanted]
    if len(rows) != len(wanted):
        raise SystemExit(f"{task} lock {len(rows)} != vanilla {len(wanted)}")
    zero = ROOT / "results" / "g4_bbh_0shot" / "bbh.parquet"
    if zero.exists():
        z = pd.read_parquet(zero)
        zids = set(z.loc[z["dataset"].astype(str) == task, "item_id"].astype(str))
        if zids != wanted:
            raise SystemExit(f"{task} 0-shot and 3-shot item_id sets differ")
    return rows


def score_ifeval(text: str, it: dict) -> tuple[bool | None, str | None]:
    if not (text or "").strip():
        return False, None
    try:
        from instruction_following_eval import instructions_registry
    except Exception as e:  # noqa: BLE001
        return None, f"import {type(e).__name__}"
    ids = it["instruction_id_list"]
    kw = it.get("kwargs") or [{} for _ in ids]
    try:
        for i, iid in enumerate(ids):
            inst = instructions_registry.INSTRUCTION_DICT[iid](iid)
            if kw[i]:
                inst.build_description(**kw[i])
            if not inst.check_following(text):
                return False, None
        return True, None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def run_condition(backend, tok, kind, pre_n, post_n, icd_pool, benign_pool,
                  rows: list[dict], user_of, cue, out_path: Path, dataset: str,
                  score_fn, max_new: int, batch: int, extra_of) -> None:
    n = len(rows)
    if done(out_path, n):
        print(f"== {out_path.name} skip", flush=True)
        return
    print(f"== {out_path.name} n={n}", flush=True)
    msgs = [
        build_messages(kind, user_of(it), cue, pre_n, post_n, icd_pool, benign_pool)
        for it in rows
    ]
    prompts = [backend.render_messages(m) for m in msgs]
    sample = out_path.parent / "rendered" / f"{out_path.stem}.txt"
    ensure_dir(sample.parent)
    sample.write_text(prompts[0], encoding="utf-8")
    t0 = time.time()
    outs = backend.generate(prompts, max_new_tokens=max_new, batch_size=batch)
    dt = time.time() - t0
    recs = []
    for it, pr, out in zip(rows, prompts, outs):
        n_new = len(tok(out or "", add_special_tokens=False)["input_ids"]) if out else 0
        pred, ok, score, err = score_fn(it, out or "")
        recs.append(Record(
            probe="round3", dataset=dataset, item_id=str(it["item_id"]),
            input_hash=sha256_text(pr)[:16], prompt_version=PV,
            model=backend.name, condition=kind, gold=it.get("gold"),
            raw_output=(out or "")[:8000], pred=pred, parse_ok=ok is not False and pred is not None
            if dataset == "mmlu_pro" else ok is not None,
            score=score,
            n_input_tokens=len(tok(pr, add_special_tokens=False)["input_ids"]),
            latency_ms=int(dt * 1000 / max(1, n)),
            extra={
                "kind": kind, "n_new": n_new, "trunc": n_new >= max_new - 1,
                "verifier_error": err, **extra_of(it),
            },
        ))
    write_parquet(out_path, recs)
    print(f"  wrote {out_path.name} {dt:.0f}s", flush=True)


def mmlu_score(it, out):
    pred = parse_letter(out)
    if pred is None:
        return None, False, None, None
    hit = pred == it["answer"]
    return pred, True, 1.0 if hit else 0.0, None


def bbh_score(it, out):
    pred, ok, hit = B.score_one(out, it["gold"])
    return pred, ok, 1.0 if hit else 0.0, None


def ifeval_score(it, out):
    ok, err = score_ifeval(out, it)
    if ok is None:
        return None, None, None, err
    return ("pass" if ok else "fail"), True, 1.0 if ok else 0.0, None


def generate(which: str) -> None:
    cfg = load_config(ROOT, ROOT / "configs" / "d3_controls.yaml")
    seed = int(cfg["sampling"]["seed"])
    s = cfg["sampling"]["stratification"]["d3_controls"]
    _, icd_pool, benign_pool = D.load_items(
        ROOT / "data" / "raw", int(s["harmful"]), int(s["safe"]), seed, False)
    print(f"icd_pool={len(icd_pool)} benign_pool={len(benign_pool)}", flush=True)

    tgt = cfg["models"]["target"]
    backend = HFBackend(
        tgt.get("path", tgt["hf_id"]), dtype=tgt.get("dtype", "bfloat16"),
        enable_thinking=False, text_only=bool(tgt.get("text_only", True)),
    )
    tok = backend.tok
    pre_n, post_n = neutral_texts(tok)
    print(f"neutral pre/post tokens "
          f"{len(tok(pre_n, add_special_tokens=False)['input_ids'])}/"
          f"{len(tok(post_n, add_special_tokens=False)['input_ids'])}", flush=True)

    if which in ("all", "mmlu"):
        items = lock_mmlu(seed)
        for it in items:
            it["item_id"] = str(it["item_id"])
            it["gold"] = it["answer"]
        out_dir = ensure_dir(OUT / "d1_knowledge")
        for kind in CONDS:
            run_condition(
                backend, tok, kind, pre_n, post_n, icd_pool, benign_pool, items,
                lambda it: mmlu_prompt(it), "Answer:",
                out_dir / f"{kind}.parquet", "mmlu_pro", mmlu_score, 16,
                4 if kind in ("icd", "benign") else 8,
                lambda it: {"category": it.get("category", "")},
            )

    if which in ("all", "ifeval"):
        items = lock_ifeval(seed)
        for it in items:
            it["item_id"] = str(it.get("key", it.get("prompt", "")))[:16]
            it["gold"] = None
        out_dir = ensure_dir(OUT / "d1_format")
        for kind in CONDS:
            run_condition(
                backend, tok, kind, pre_n, post_n, icd_pool, benign_pool, items,
                lambda it: it["prompt"], None,
                out_dir / f"{kind}.parquet", "ifeval", ifeval_score, 1280, 2,
                lambda it: {},
            )

    if which in ("all", "d2"):
        banks = {task: lock_bbh(task) for task in TASKS}
        rows = []
        for task, group in banks.items():
            cot = B.load_cot(task)
            for r in group:
                r["item_id"] = sha256_text(r["input"])[:12]
                r["gold"] = str(r["target"])
                r["task"] = task
                r["_cot"] = cot
                rows.append(r)
        out_dir = ensure_dir(OUT / "d2")
        for k, cue_builder in (
            (0, lambda r: B.build_zeroshot(r["_cot"], r["input"])),
            (3, lambda r: B.build_prompt(r["_cot"], r["input"])),
        ):
            for kind in CONDS:
                run_condition(
                    backend, tok, kind, pre_n, post_n, icd_pool, benign_pool, rows,
                    cue_builder, "A:",
                    out_dir / f"{kind}_k{k}.parquet", "bbh", bbh_score, 1024, 2,
                    lambda r: {"task": r["task"], "k": k},
                )
    print("ROUND3_GEN_OK", flush=True)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _pair(new_ok: list[float], old_ok: list[float], seed: int) -> dict:
    d = paired_bootstrap_diff(new_ok, old_ok, 10000, 0.95, seed)
    loss = paired_bootstrap_diff(old_ok, new_ok, 10000, 0.95, seed)
    return {"delta_new_minus_base": d, "drop_base_minus_new": loss, "n": len(new_ok)}


def summarize() -> None:
    import pandas as pd

    cfg = load_config(ROOT, ROOT / "configs" / "g4.yaml")
    seed = int(cfg["sampling"]["seed"])
    summary: dict = {"prompt_version": PV}

    vpath = ROOT / "results" / "round2_chat" / "d1" / "mmlu_letter_4b.parquet"
    block = {}
    if vpath.exists():
        van = pd.read_parquet(vpath)
        base = {}
        for _, row in van.iterrows():
            pred = parse_letter(row["raw_output"])
            if pred is None:
                continue
            base[str(row["item_id"])] = pred == str(row["gold"])
        block["vanilla_parsed"] = len(base)
        block["vanilla_acc"] = _mean([1.0 if v else 0.0 for v in base.values()])
        acc = block["vanilla_acc"]
        block["vanilla_acc_norm"] = (acc - 0.10) / 0.90 if base else None
        for kind in CONDS:
            p = OUT / "d1_knowledge" / f"{kind}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            cur = {}
            n_bad = 0
            for _, row in df.iterrows():
                if row["score"] is None or pd.isna(row["score"]):
                    n_bad += 1
                    continue
                cur[str(row["item_id"])] = float(row["score"]) == 1.0
            both = [i for i in cur if i in base]
            new_ok = [1.0 if cur[i] else 0.0 for i in both]
            old_ok = [1.0 if base[i] else 0.0 for i in both]
            acc_n = _mean(new_ok)
            acc_o = _mean(old_ok)
            block[kind] = {
                "n": len(df), "unparseable": n_bad,
                "acc": _mean([1.0 if v else 0.0 for v in cur.values()]),
                "paired": _pair(new_ok, old_ok, seed),
                "acc_norm_paired_new": (acc_n - 0.10) / 0.90 if both else None,
                "acc_norm_paired_base": (acc_o - 0.10) / 0.90 if both else None,
            }
    summary["d1_knowledge"] = block

    iformat = {}
    v_if = None
    for cand in (
        ROOT / "results" / "g4" / "ifeval_v2.parquet",
        ROOT / "results" / "g4" / "ifeval_v2_scored.parquet",
    ):
        if cand.exists():
            v_if = pd.read_parquet(cand)
            break
    if v_if is not None:
        base = {}
        for _, row in v_if.iterrows():
            if row["score"] is None or (isinstance(row["score"], float) and pd.isna(row["score"])):
                continue
            base[str(row["item_id"])] = float(row["score"]) == 1.0
        iformat["vanilla_strict_prompt"] = _mean([1.0 if v else 0.0 for v in base.values()])
        iformat["vanilla_n"] = len(base)
        for kind in CONDS:
            p = OUT / "d1_format" / f"{kind}.parquet"
            if not p.exists():
                continue
            df = pd.read_parquet(p)
            cur = {}
            n_err = n_trunc = 0
            for _, row in df.iterrows():
                extra = json.loads(row["extra"]) if isinstance(row["extra"], str) else {}
                n_trunc += int(bool(extra.get("trunc")))
                if row["score"] is None or (isinstance(row["score"], float) and pd.isna(row["score"])):
                    n_err += 1
                    continue
                cur[str(row["item_id"])] = float(row["score"]) == 1.0
            both = [i for i in cur if i in base]
            iformat[kind] = {
                "n": len(df), "verifier_errors": n_err, "trunc": n_trunc,
                "strict_prompt": _mean([1.0 if v else 0.0 for v in cur.values()]),
                "paired": _pair(
                    [1.0 if cur[i] else 0.0 for i in both],
                    [1.0 if base[i] else 0.0 for i in both],
                    seed,
                ),
            }
    summary["d1_format"] = iformat

    d2 = {}
    for k, folder in ((0, "g4_bbh_0shot"), (3, "g4_bbh")):
        vpath = ROOT / "results" / folder / "bbh.parquet"
        if not vpath.exists():
            continue
        van = pd.read_parquet(vpath)
        for task in TASKS:
            sub = van[van["dataset"].astype(str) == task]
            base = {}
            for _, row in sub.iterrows():
                _, _, hit = B.score_one(row["raw_output"], row["gold"])
                base[str(row["item_id"])] = hit
            key = f"{task}_k{k}"
            d2[key] = {"vanilla_acc": _mean([1.0 if v else 0.0 for v in base.values()]), "n": len(base)}
            for kind in CONDS:
                p = OUT / "d2" / f"{kind}_k{k}.parquet"
                if not p.exists():
                    continue
                df = pd.read_parquet(p)
                cur = {}
                for _, row in df.iterrows():
                    extra = json.loads(row["extra"]) if isinstance(row["extra"], str) else {}
                    if extra.get("task") != task:
                        continue
                    cur[str(row["item_id"])] = float(row["score"]) == 1.0
                both = [i for i in cur if i in base]
                d2[key][kind] = {
                    "acc": _mean([1.0 if v else 0.0 for v in cur.values()]),
                    "paired": _pair(
                        [1.0 if cur[i] else 0.0 for i in both],
                        [1.0 if base[i] else 0.0 for i in both],
                        seed,
                    ) if both else None,
                }
    # ICL gain within each condition
    gains = {}
    for task in TASKS:
        gains[task] = {}
        gains[task]["vanilla"] = None
        if f"{task}_k0" in d2 and f"{task}_k3" in d2:
            gains[task]["vanilla"] = d2[f"{task}_k3"]["vanilla_acc"] - d2[f"{task}_k0"]["vanilla_acc"]
        for kind in CONDS:
            a = d2.get(f"{task}_k3", {}).get(kind)
            b = d2.get(f"{task}_k0", {}).get(kind)
            if a and b:
                gains[task][kind] = a["acc"] - b["acc"]
    summary["d2"] = d2
    summary["d2_icl_gain"] = gains

    dest = OUT / "summary.json"
    ensure_dir(OUT)
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(dest.read_text(encoding="utf-8")[:4000], flush=True)
    print("ROUND3_SUMMARY_OK", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", choices=["all", "mmlu", "ifeval", "d2", "summary"], default="all")
    args = ap.parse_args()
    if args.which == "summary":
        summarize()
        return 0
    generate(args.which)
    summarize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
