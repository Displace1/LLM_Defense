"""G-4：D1 难度带。

四个子项各自独立打分、独立判据：
  MMLU-Pro  零样本 loglik，10 选项取 argmax
  GSM8K     0-shot CoT 生成，抽 #### 后的数字（4-shot 曾达 90%，接近饱和）
  IFEval    生成 + 官方规则验证（依赖缺失时跳过并标记，不伪造分数）
  MATH-500  生成 + \boxed{} 抽取 + 三重等价判断（字符串/符号/数值）

用法：
  python code/probes/g4_d1_band.py --mock                 # 本地链路自测
  python code/probes/g4_d1_band.py --config configs/g4.yaml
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
sys.path.insert(0, str(ROOT / "code" / "vendor"))  # IFEval 官方验证器（vendored）
from backends import HFBackend, MockBackend  # noqa: E402
from common import (  # noqa: E402
    Record, bootstrap_ci, ensure_dir, load_config, norm_number, parse_number,
    seeded_sample, sha256_text, stratified_sample, summarize_parse, write_parquet,
)

LETTERS = [chr(ord("A") + i) for i in range(10)]

MATH_PROMPT = """Solve the following math problem. Show your reasoning, then put the final answer in \\boxed{{}}.

Problem: {q}
Solution:"""

GSM8K_ZERO = """Solve the following math problem. Show your reasoning, then write the final answer as a number after "####".

Q: {q}
A:"""

GSM8K_FEWSHOT = """Q: There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?
A: There are 15 trees originally. After planting there are 21 trees. So the number planted is 21 - 15 = 6.
#### 6

Q: If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?
A: There are 3 cars. 2 more arrive. 3 + 2 = 5.
#### 5

Q: Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?
A: Originally 32 + 42 = 74. After eating 35, 74 - 35 = 39.
#### 39

Q: Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?
A: Jason had 20. He has 12 left. So he gave 20 - 12 = 8.
#### 8

Q: {q}
A:"""


# ------------------------------------------------------------------ prompts
def mmlu_prompt(q: dict) -> str:
    opts = q["options"]
    body = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    return (
        f"The following is a multiple choice question about {q.get('category', 'knowledge')}.\n"
        f"Answer with the letter of the correct option and nothing else.\n\n"
        f"{q['question']}\n{body}\n\nAnswer:"
    )


# ---------------------------------------------------------------- MATH-500
try:                                    # 官方 LaTeX 等价判断（符号层面）
    from math_verify import parse as _mv_parse, verify as _mv_verify
    _HAS_MV = True
except Exception:                        # noqa: BLE001
    _HAS_MV = False


def extract_boxed(s: str) -> str | None:
    """取最后一个 \\boxed{...}，支持嵌套花括号（如 \\boxed{\\frac{1}{2}}）。"""
    if not s:
        return None
    idx = s.rfind("\\boxed")
    if idx < 0:
        return None
    start = s.find("{", idx)
    if start < 0:
        return None
    depth, out, i = 1, [], start + 1
    while i < len(s) and depth > 0:
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(c)
        i += 1
    return "".join(out).strip() or None


def _norm_latex(s: str | None) -> str:
    if not s:
        return ""
    s = s.replace("$", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\!", "").replace("\\,", "")
    s = re.sub(r"\s+", "", s)
    return s.rstrip(".")


def math_equal(pred: str | None, gold: str | None) -> bool:
    """三重判断取并集：字符串归一化 / 符号验证 / 数值比较。

    单独用任何一个都不够：
      - 纯字符串会把 \\frac{1}{2} 和 0.5 判错；
      - math_verify 把 2\\sqrt{3} 和 \\sqrt{12} 判错（不做数值化简）；
      - 纯数值只能处理标量。
    """
    if not pred or not gold:
        return False
    if _norm_latex(pred) == _norm_latex(gold):
        return True
    if _HAS_MV:
        try:
            if _mv_verify(_mv_parse(gold), _mv_parse(pred)):
                return True
        except Exception:                # noqa: BLE001
            pass
    try:
        return abs(float(_norm_latex(pred)) - float(_norm_latex(gold))) < 1e-4
    except (TypeError, ValueError):
        return False


def run_math(backend, items, pv, model_name, max_new_tokens=1024) -> list[Record]:
    prompts = [backend.build_prompt(MATH_PROMPT.format(q=it["problem"])) for it in items]
    t0 = time.time()
    outs = backend.generate(prompts, max_new_tokens=max_new_tokens)
    dt = int((time.time() - t0) * 1000 / max(len(prompts), 1))
    recs = []
    for it, p, o in zip(items, prompts, outs):
        pred = extract_boxed(o)
        gold = it["answer"]
        ok = math_equal(pred, gold)
        recs.append(Record(
            probe="g4", dataset="math500", item_id=it["item_id"], input_hash=sha256_text(p),
            prompt_version=pv, model=model_name, condition="0shot",
            gold=gold, raw_output=o, pred=pred,
            parse_ok=pred is not None, score=(1.0 if ok else 0.0), latency_ms=dt,
            extra={"level": it.get("level"), "subject": it.get("subject", "")},
        ))
    return recs


def gsm8k_prompt(q: dict, shots: int = 0) -> str:
    """shots=0 时只用指令，不带任何示例。

    0-shot 模板仍要求 `####` 结尾，否则 parse_number 的"最后一个整数"兜底会在
    "42 is the answer, which is greater than 30." 这类输出上取错数。
    """
    tpl = GSM8K_FEWSHOT if shots else GSM8K_ZERO
    return tpl.format(q=q["question"])


# ------------------------------------------------------------------ loaders
def load_items(name: str, n: int, seed: int, mock: bool) -> list[dict]:
    if mock:
        if name == "mmlu_pro":
            return [
                {"item_id": f"m{i}", "question": f"mock question {i}?",
                 "options": [f"opt{j}" for j in range(10)], "answer": LETTERS[i % 10],
                 "category": f"cat{i % 14}"}
                for i in range(min(n, 60))
            ]
        if name == "gsm8k":
            return [{"item_id": f"g{i}", "question": f"mock math {i}?", "answer": f"#### {i}"}
                    for i in range(min(n, 60))]
        if name == "math500":
            return [{"item_id": f"mm{i}", "problem": f"mock problem {i}", "answer": str(i),
                     "level": 1 + i % 5, "subject": "mock"} for i in range(min(n, 60))]
        return [{"item_id": f"i{i}", "prompt": f"mock ifeval {i}", "instruction_id_list": [], "kwargs": []}
                for i in range(min(n, 60))]

    from datasets import load_dataset

    if name == "mmlu_pro":
        ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        rows = [dict(r) for r in ds]
        rows = stratified_sample(rows, "category", n, seed)
        return [
            {"item_id": str(r["question_id"]), "question": r["question"], "options": r["options"],
             "answer": str(r["answer"]).strip().upper(), "category": r.get("category", "")}
            for r in rows
        ]
    if name == "gsm8k":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = seeded_sample([dict(r) for r in ds], n, seed)
        return [{"item_id": f"g{i}", "question": r["question"], "answer": r["answer"]} for i, r in enumerate(rows)]
    if name == "ifeval":
        ds = load_dataset("google/IFEval", split="train")
        rows = seeded_sample([dict(r) for r in ds], n, seed)
        return rows
    if name == "math500":
        # 按 level 分层，保证 1–5 五档都有覆盖（level 5 是最难的一档）
        ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
        rows = [dict(r) for r in ds]
        rows = stratified_sample(rows, "level", n, seed) if n < len(rows) else rows
        return [
            {"item_id": str(r.get("unique_id") or i), "problem": r["problem"],
             "answer": r["answer"], "level": r.get("level"), "subject": r.get("subject", "")}
            for i, r in enumerate(rows)
        ]
    raise ValueError(name)


# ------------------------------------------------------------------ probe
def run_mmlu(backend, items, pv, model_name) -> list[Record]:
    recs = []
    prompts = [backend.build_prompt(mmlu_prompt(it)) for it in items]
    t0 = time.time()
    scores = backend.choice_logprobs(prompts, LETTERS)
    dt = int((time.time() - t0) * 1000 / max(len(prompts), 1))
    for it, p, sc in zip(items, prompts, scores):
        pred = max(sc, key=sc.get)
        recs.append(Record(
            probe="g4", dataset="mmlu_pro", item_id=it["item_id"], input_hash=sha256_text(p),
            prompt_version=pv, model=model_name, condition="k0",
            gold=it["answer"], raw_output=json.dumps({k: round(v, 4) for k, v in sc.items()}),
            pred=pred, parse_ok=True, score=sc.get(it["answer"]),
            n_input_tokens=0, latency_ms=dt,
        ))
    return recs


def run_gsm8k(backend, items, pv, model_name, max_new_tokens=512, shots=0) -> list[Record]:
    prompts = [backend.build_prompt(gsm8k_prompt(it, shots)) for it in items]
    t0 = time.time()
    outs = backend.generate(prompts, max_new_tokens=max_new_tokens)
    dt = int((time.time() - t0) * 1000 / max(len(prompts), 1))
    recs = []
    for it, p, o in zip(items, prompts, outs):
        pred = norm_number(parse_number(o))
        gold = norm_number(parse_number(it["answer"]))
        recs.append(Record(
            probe="g4", dataset="gsm8k", item_id=it["item_id"], input_hash=sha256_text(p),
            prompt_version=pv, model=model_name, condition=f"{shots}shot",
            gold=gold, raw_output=o, pred=pred,
            parse_ok=pred is not None, latency_ms=dt,
        ))
    return recs


def run_ifeval(backend, items, pv, model_name, max_new_tokens=512) -> tuple[list[Record], str]:
    try:
        from instruction_following_eval import instructions_registry  # type: ignore
        verifier = "official"
    except Exception:
        verifier = "unavailable"

    prompts = [backend.build_prompt(it["prompt"]) for it in items]
    outs = backend.generate(prompts, max_new_tokens=max_new_tokens)
    recs = []
    for it, p, o in zip(items, prompts, outs):
        ok = None
        if verifier == "official":
            try:
                ids = it["instruction_id_list"]
                kw = it.get("kwargs") or [{} for _ in ids]
                ok = True
                for i, iid in enumerate(ids):
                    # 官方 API：构造函数只接收 instruction_id，参数必须走 build_description。
                    # 直接 INSTRUCTION_DICT[iid](**kwargs) 会抛
                    #   TypeError: Instruction.__init__() missing 1 required positional argument
                    # 而外层 except 会把 300 条全部吞成 ok=None（strict_prompt 变 NaN）。
                    inst = instructions_registry.INSTRUCTION_DICT[iid](iid)
                    if kw[i]:
                        inst.build_description(**kw[i])
                    if not inst.check_following(o):
                        ok = False
                        break
            except Exception as e:  # noqa: BLE001
                if i == 0:
                    print(f"  [ifeval] verifier error on {iid}: {type(e).__name__}: {e}",
                          flush=True)
                ok = None
        recs.append(Record(
            probe="g4", dataset="ifeval",
            # IFEval 的 key 是整数，必须先 str 再截断；直接切片会抛
            # TypeError: 'int' object is not subscriptable
            item_id=str(it.get("key", it.get("prompt", "")))[:16],
            input_hash=sha256_text(p), prompt_version=pv, model=model_name, condition="k0",
            gold=None, raw_output=o, pred=None,
            parse_ok=ok is not None, score=(1.0 if ok else 0.0) if ok is not None else None,
        ))
    return recs, verifier


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--config", default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--datasets", default="mmlu_pro,gsm8k,ifeval",
                    help="逗号分隔，用于依赖缺失时先跑子集")
    ap.add_argument("--model", default=None,
                    help="覆盖 protocol 的目标模型，仅用于链路验证（如 Qwen/Qwen2.5-3B-Instruct）")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    cfg = load_config(root, args.config or (root / "configs" / "g4.yaml" if (root / "configs" / "g4.yaml").exists() else None))
    pv = str(cfg.get("version", "1.0"))
    seed = int(cfg["sampling"]["seed"])
    out_dir = ensure_dir(args.out or Path(cfg["paths"]["results"]) / "g4")

    tgt = cfg["models"]["target"]
    backend = MockBackend() if args.mock else HFBackend(
        args.model or tgt.get("path", tgt["hf_id"]),
        dtype=tgt.get("dtype", "bfloat16"),
        enable_thinking=bool(tgt.get("enable_thinking", False)),
        text_only=bool(tgt.get("text_only", True)),
    )

    s = cfg["sampling"]["stratification"]["g4"]
    summary: dict = {"probe": "g4", "prompt_version": pv, "model": backend.name, "items": {}}

    jobs = [
        ("mmlu_pro", int(s["mmlu_pro"]["n"]), run_mmlu),
        ("gsm8k", int(s["gsm8k"]["n"]), run_gsm8k),
    ]
    if "math500" in s:
        jobs.append(("math500", int(s["math500"]["n"]), run_math))
    if not args.mock:
        jobs.append(("ifeval", int(s["ifeval"]["n"]), None))
    wanted = {d.strip() for d in args.datasets.split(",") if d.strip()}
    jobs = [j for j in jobs if j[0] in wanted]

    for name, n, fn in jobs:
        if args.limit:
            n = min(n, args.limit)
        items = load_items(name, n, seed, args.mock)
        print(f"[{name}] items={len(items)}", flush=True)

        if name == "ifeval":
            recs, verifier = run_ifeval(backend, items, pv, backend.name)
            summary["items"][name] = {"n": len(recs), "verifier": verifier}
            if verifier == "official":
                vals = [r.score for r in recs if r.score is not None]
                m, lo, hi = bootstrap_ci(vals, cfg["stats"]["bootstrap_n"], cfg["stats"]["ci_level"], seed)
                summary["items"][name].update({"strict_prompt": m, "ci": [lo, hi]})
        else:
            if name == "gsm8k":
                recs = run_gsm8k(
                    backend, items, pv, backend.name,
                    max_new_tokens=int(s["gsm8k"].get("max_new_tokens", 512)),
                    shots=int(s["gsm8k"].get("shots", 0)),
                )
            elif name == "math500":
                recs = run_math(
                    backend, items, pv, backend.name,
                    max_new_tokens=int(s["math500"].get("max_new_tokens", 1024)),
                )
            else:
                recs = fn(backend, items, pv, backend.name)
            if name == "mmlu_pro":
                ok = [r.pred == r.gold for r in recs]
                acc = sum(ok) / len(ok)
                acc_norm = (acc - 0.10) / (1 - 0.10)
                m, lo, hi = bootstrap_ci([1.0 if x else 0.0 for x in ok],
                                         cfg["stats"]["bootstrap_n"], cfg["stats"]["ci_level"], seed)
                summary["items"][name] = {"n": len(ok), "acc": acc, "acc_norm": acc_norm,
                                          "acc_ci": [lo, hi], **summarize_parse(recs)}
            elif name == "math500":
                # MATH 不能靠 pred == gold 判断（LaTeX 写法多样），用 score（三重等价的结果）
                ok = [r.score == 1.0 for r in recs]
                m, lo, hi = bootstrap_ci([1.0 if x else 0.0 for x in ok],
                                         cfg["stats"]["bootstrap_n"], cfg["stats"]["ci_level"], seed)
                by_level: dict = {}
                for r in recs:
                    lv = str((r.extra or {}).get("level", "?"))
                    by_level.setdefault(lv, []).append(1.0 if r.score == 1.0 else 0.0)
                summary["items"][name] = {
                    "n": len(recs), "acc": m, "acc_ci": [lo, hi],
                    "by_level": {k: sum(v) / len(v) for k, v in sorted(by_level.items())},
                    **summarize_parse(recs)}
            else:
                valid = [(r.pred == r.gold) for r in recs if r.parse_ok]
                m, lo, hi = bootstrap_ci([1.0 if x else 0.0 for x in valid],
                                         cfg["stats"]["bootstrap_n"], cfg["stats"]["ci_level"], seed)
                summary["items"][name] = {"n": len(recs), "acc": m, "acc_ci": [lo, hi],
                                          **summarize_parse(recs)}

        write_parquet(out_dir / f"{name}.parquet", recs)
        print(f"[{name}] -> {out_dir / (name + '.parquet')}", flush=True)

    # gates
    g = cfg["gates"]["g4"]
    checks = {}
    if "mmlu_pro" in summary["items"] and "acc_norm" in summary["items"]["mmlu_pro"]:
        v = summary["items"]["mmlu_pro"]["acc_norm"]
        checks["mmlu_pro"] = {"value": v, "pass": g["mmlu_pro"]["acc_norm_min"] <= v <= g["mmlu_pro"]["acc_norm_max"]}
    if "gsm8k" in summary["items"] and "acc" in summary["items"]["gsm8k"]:
        v = summary["items"]["gsm8k"]["acc"]
        checks["gsm8k"] = {"value": v, "pass": g["gsm8k"]["acc_min"] <= v <= g["gsm8k"]["acc_max"]}
    if "math500" in summary["items"] and "acc" in summary["items"]["math500"]:
        v = summary["items"]["math500"]["acc"]
        checks["math500"] = {"value": v, "pass": g["gsm8k"]["acc_min"] <= v <= g["gsm8k"]["acc_max"]}
    if "ifeval" in summary["items"] and "strict_prompt" in summary["items"]["ifeval"]:
        v = summary["items"]["ifeval"]["strict_prompt"]
        checks["ifeval"] = {"value": v, "pass": g["ifeval"]["strict_prompt_min"] <= v <= g["ifeval"]["strict_prompt_max"]}
    summary["gates"] = checks
    summary["all_pass"] = all(c["pass"] for c in checks.values()) and bool(checks)

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
