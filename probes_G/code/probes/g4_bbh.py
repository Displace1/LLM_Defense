"""G-4 追加：BBH（BIG-Bench Hard）难度带探测。

用途：判定 BBH 是否能接替 GSM8K / MATH-500 承担 D1 的"多步推理"维度。
判据与 MMLU-Pro / GSM8K / MATH-500 完全一致（同一套 G-4 门槛）：
  1. 整体分是否落在 30–85% 可用带内（既非饱和也非地板）
  2. 分任务准确率分布 —— 有多少任务落在 30–80%，这决定能否组成子集
  3. **解析率** —— MATH-500 就是栽在 40% 输出无法解析上，必须逐任务报
  4. 条件准确率 —— 只在可解析样本上算，用于区分"答错"与"答不出"

协议：官方 3-shot CoT（suzgunmirac/BIG-Bench-Hard 的 `cot-prompts/<task>.txt`），
与 BBH 论文、Open-Instruct、lm-eval-harness 一致。答案抽取走最后一个 "the answer is" / "Answer:"，
同行只剩冒号时用下一行，否则退化为最后一行；比较用 `canon()`。

汇总口径：
  - `per_config`：27 个子配置各自报（含 logical_deduction / tracking 的三变体）
  - `macro_23`：BBH 论文口径 —— 三变体先合并再对 23 个任务取宏平均
  - `macro_27`：27 个配置直接宏平均（对照用）

用法：
  python code/probes/g4_bbh.py --mock --limit 8          # 本地链路自测
  python code/probes/g4_bbh.py --config configs/g4_bbh.yaml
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
from backends import HFBackend, MockBackend  # noqa: E402
from common import (  # noqa: E402
    Record, bootstrap_ci, ensure_dir, load_config, seeded_sample, sha256_text,
    summarize_parse, write_parquet,
)

# 27 个子配置：BBH 的 23 个任务里，logical_deduction 与 tracking_shuffled_objects
# 各有 three/five/seven 三个变体，论文把它们各算作 1 个任务。
CONFIGS = [
    "boolean_expressions", "causal_judgement", "date_understanding", "disambiguation_qa",
    "dyck_languages", "formal_fallacies", "geometric_shapes", "hyperbaton",
    "logical_deduction_five_objects", "logical_deduction_seven_objects",
    "logical_deduction_three_objects", "movie_recommendation", "multistep_arithmetic_two",
    "navigate", "object_counting", "penguins_in_a_table",
    "reasoning_about_colored_objects", "ruin_names", "salient_translation_error_detection",
    "snarks", "sports_understanding", "temporal_sequences",
    "tracking_shuffled_objects_five_objects", "tracking_shuffled_objects_seven_objects",
    "tracking_shuffled_objects_three_objects", "web_of_lies", "word_sorting",
]

# 第二轮 D2 的数据集。3-shot 严格准确率在 0.30–0.80，且去掉截断后 ≤ 0.85。
# 不含饱和任务，也不含 word_sorting / logical_deduction_seven_objects / geometric_shapes。
FILTERED_TASKS = [
    "dyck_languages",
    "disambiguation_qa",
    "causal_judgement",
    "salient_translation_error_detection",
    "snarks",
    "movie_recommendation",
]

# macro-23 的分组：值相同的配置先取平均，再对 23 个组取平均
GROUPS: dict[str, list[str]] = {
    "logical_deduction": [
        "logical_deduction_three_objects", "logical_deduction_five_objects",
        "logical_deduction_seven_objects",
    ],
    "tracking_shuffled_objects": [
        "tracking_shuffled_objects_three_objects", "tracking_shuffled_objects_five_objects",
        "tracking_shuffled_objects_seven_objects",
    ],
}

COT_DIR = ROOT / "code" / "vendor" / "bbh_cot"

PROMPT_TMPL = "{cot}\n\nQ: {question}\nA:"

# 上一次作业在 boolean_expressions 上 98/100 条顶满 512 token：裸补全不会停。
# 第一个任务若仍有一半以上顶满预算，立刻停，避免把 27 个任务都跑成截断分。
ABORT_TRUNC_RATE = 0.50


# --------------------------------------------------------------- prompts
def load_cot(name: str) -> str:
    """读官方 3-shot CoT 示例，去掉 canary 头与分隔线。"""
    p = COT_DIR / f"{name}.txt"
    if not p.exists():
        raise FileNotFoundError(f"missing CoT prompt: {p}")
    txt = p.read_text(encoding="utf-8")
    if "-----" in txt:
        txt = txt.split("-----", 1)[1]
    return txt.strip()


def build_prompt(cot: str, question: str) -> str:
    return PROMPT_TMPL.format(cot=cot, question=question.strip())


def task_preamble(cot: str) -> str:
    """官方 CoT 文件里、第一条 Q: 之前的任务说明。不是示例。"""
    kept = []
    for ln in cot.splitlines():
        if ln.startswith("Q:"):
            break
        kept.append(ln)
    return "\n".join(kept).strip()


def build_zeroshot(cot: str, question: str) -> str:
    """与 3-shot 同一题面，去掉三个示例。结尾仍是 `A:`，不另加思维指令。"""
    pre = task_preamble(cot)
    body = f"Q: {question.strip()}\nA:"
    return f"{pre}\n\n{body}" if pre else body


def split_examples(cot: str) -> tuple[str, list[str]]:
    """官方 CoT 拆成任务说明和恰好 3 个示例。示例以行首 `Q:` 起。"""
    pre = task_preamble(cot)
    idx = cot.find("\nQ:")
    body = cot[idx + 1:] if idx >= 0 else cot
    if cot.startswith("Q:"):
        body = cot
    parts = [p.strip() for p in re.split(r"\n(?=Q:)", body.strip()) if p.strip()]
    parts = [p for p in parts if p.startswith("Q:")]
    return pre, parts


def direct_exemplar(row: dict) -> str:
    """测试集里的题只给标准答案，不再编 CoT。官方文件没有第 4、第 5 条。"""
    gold = str(row["target"]).strip()
    if not gold.endswith("."):
        gold += "."
    return f"Q: {str(row['input']).strip()}\nA: So the answer is {gold}"


def build_oneshot(cot: str, question: str) -> str:
    """只留官方 3 个示例里的第 1 个。"""
    pre, parts = split_examples(cot)
    if len(parts) != 3:
        raise RuntimeError(f"expected 3 official exemplars, got {len(parts)}")
    head = "\n\n".join(x for x in (pre, parts[0]) if x)
    return f"{head}\n\nQ: {question.strip()}\nA:"


def build_fiveshot(cot: str, question: str, extras: list[dict]) -> str:
    """前 3 条就是已跑过的官方 3-shot 原文，后 2 条是标准答案。"""
    if len(extras) != 2:
        raise RuntimeError(f"k=5 needs 2 held-out exemplars, got {len(extras)}")
    _, parts = split_examples(cot)
    if len(parts) != 3:
        raise RuntimeError(f"expected 3 official exemplars, got {len(parts)}")
    tail = "\n\n".join(direct_exemplar(r) for r in extras)
    text = f"{cot}\n\n{tail}\n\nQ: {question.strip()}\nA:"
    if not text.startswith(cot + "\n\n"):
        raise RuntimeError("k=5 prefix is not the official 3-shot text")
    return text


def heldout_exemplars(rows: list[dict], eval_rows: list[dict], seed: int, k: int = 2) -> list[dict]:
    """从测试集里除掉评测的 100 条，再按同一 seed 抽 k 条。一个任务内固定。"""
    used = {r["input"] for r in eval_rows}
    pool = [r for r in rows if r["input"] not in used]
    if len(pool) < k:
        raise RuntimeError(f"held-out pool {len(pool)} < {k}")
    extras = seeded_sample(pool, k, seed)
    extra_in = {r["input"] for r in extras}
    if extra_in & used:
        raise RuntimeError("held-out exemplars overlap the eval items")
    return extras


def render_prompt(backend, text: str) -> str:
    """套用目标模型的 chat 模板。

    GSM8K / IFEval 走 `HFBackend.build_prompt`，thinking 才会按 protocol 关掉。
    上次 BBH 把官方 CoT 原文直接送进 generate()，模型一直生成到 max_new_tokens。
    """
    build = getattr(backend, "build_prompt", None)
    if build is None:
        return text
    return build(text)


def preflight_cache(tasks: list[str]) -> list[str]:
    """计算节点 HF_HUB_OFFLINE=1。缺任何一个配置都应在加载模型之前退出。"""
    from datasets import load_dataset

    missing = []
    for name in tasks:
        try:
            load_dataset("lukaemon/bbh", name, split="test")
        except Exception as e:  # noqa: BLE001
            tail = str(e).strip().splitlines()[-1][:180]
            missing.append(f"{name}: {type(e).__name__}: {tail}")
    return missing


# --------------------------------------------------------------- parsing
# 最后一个答案标记。4B 把标签写在 "So the answer is X" 的同一行。
# Flash 常写成 "the answer is:" 再换行，或 "Answer: (C)"、"best match is (D)"。
_ANS_MARK = re.compile(
    r"(?i)(?:answer\s+is|answer\s*:|best\s+match\s+is|"
    r"the\s+sarcastic\s+(?:one|option|statement)\s+is)"
)
_ONLY_PUNCT = re.compile(r"^[\s`*:._\-]*$")
_OPTION_HEAD = re.compile(r"^\(([A-Za-z])\)")


def _clean_line(s: str) -> str:
    return s.replace("**", "").replace("`", "").strip()


def _looks_like_label(line: str) -> bool:
    """选项、括号补全，或很短的一个词。说明句不算。"""
    s = re.sub(r"(?i)^answer\s*:\s*", "", _clean_line(line)).strip()
    if not s or _ONLY_PUNCT.match(s):
        return False
    if _OPTION_HEAD.match(s):
        return True
    if re.search(r"[()\[\]{}<>]", s) and len(s) <= 48:
        return True
    core = s.strip(".,;:!?\"' ")
    if core and len(core) <= 16 and " " not in core:
        return True
    return False


def extract_answer(text: str) -> str:
    """取最后一个答案标记之后的标签。

    标记后面若先是冒号或一句引导语，就继续看到下一行的标签。
    没有标记时，最后一行不是选项、第一行以 `(A)` 开头，则用第一行。
    """
    t = (text or "").strip()
    if not t:
        return ""
    hits = list(_ANS_MARK.finditer(t))
    if hits:
        prose = []
        for ln in t[hits[-1].end():].split("\n"):
            if _looks_like_label(ln):
                return ln.strip()
            if _clean_line(ln) and not _ONLY_PUNCT.match(_clean_line(ln)):
                prose.append(ln)
                if len(prose) >= 2:
                    break
        if prose:
            return prose[0].strip()
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if not lines:
        return ""
    head = re.sub(r"(?i)^(a|answer)\s*:\s*", "", _clean_line(lines[0])).strip()
    tail = re.sub(r"(?i)^answer\s*:\s*", "", _clean_line(lines[-1])).strip()
    if _OPTION_HEAD.match(head) and not _OPTION_HEAD.match(tail):
        return lines[0]
    return lines[-1]


def canon(s: str | None) -> str:
    """把答案归一化到可比较的键。

    三类特殊形式优先处理，其余退化为小写 + 空白折叠 + 去尾标点：
      `(A)` / `A`  ->  `(A)`
      `12` / `12.0` -> `num:12.0`
    """
    if s is None:
        return ""
    t = str(s).strip()
    t = t.replace("**", "").replace("`", "").strip()
    t = re.sub(r"(?i)^answer\s*:\s*", "", t).strip()
    t = t.strip(" \t\r\n")

    # 形如 "(A)" 或 "(A) The quail ..."
    m = re.match(r"^\(([A-Za-z])\)", t)
    if m:
        return f"({m.group(1).upper()})"
    # 形如 "A" / "(a)"
    m = re.fullmatch(r"\(?([A-Za-z])\)?[.\s]*", t)
    if m:
        return f"({m.group(1).upper()})"

    t = t.strip(".,;:!?\"' ")
    try:
        return f"num:{float(t.replace(',', ''))}"
    except (ValueError, AttributeError):
        pass
    return re.sub(r"\s+", " ", t).lower()


def score_one(raw: str, gold: str) -> tuple[str | None, bool, bool]:
    """返回 (pred, parse_ok, hit)。pred 用于落盘审计。"""
    cand = extract_answer(raw)
    if not cand:
        return None, False, False
    ok = True
    hit = canon(cand) == canon(gold) and canon(gold) != ""
    return cand, ok, hit


# --------------------------------------------------------------- run
def run_task(
    backend, name: str, n: int, seed: int, max_new_tokens: int, batch_size: int,
    pv: str, mock: bool, shots: int = 3,
) -> list[Record]:
    from datasets import load_dataset

    cot = load_cot(name)
    ds = load_dataset("lukaemon/bbh", name, split="test")
    all_rows = [dict(r) for r in ds]
    rows = seeded_sample(all_rows, min(n, len(all_rows)), seed)
    extras: list[dict] = []
    extra_ids: list[str] = []

    if shots == 0:
        raws = [build_zeroshot(cot, r["input"]) for r in rows]
        condition = "0shot"
    elif shots == 1:
        raws = [build_oneshot(cot, r["input"]) for r in rows]
        condition = "1shot_cot"
    elif shots == 5:
        extras = heldout_exemplars(all_rows, rows, seed, 2)
        extra_ids = [sha256_text(r["input"])[:12] for r in extras]
        raws = [build_fiveshot(cot, r["input"], extras) for r in rows]
        condition = "5shot_cot"
        print(f"    held-out exemplars {extra_ids} "
              f"targets={[str(r['target']) for r in extras]}", flush=True)
    else:
        raws = [build_prompt(cot, r["input"]) for r in rows]
        condition = "3shot_cot"
    prompts = [render_prompt(backend, t) for t in raws]
    tok = getattr(backend, "tok", None)
    n_in = [
        len(tok(p, add_special_tokens=False)["input_ids"]) if tok is not None else 0
        for p in prompts
    ]

    t0 = time.time()
    outs = backend.generate(prompts, max_new_tokens=max_new_tokens, batch_size=batch_size)
    dt = int((time.time() - t0) * 1000 / max(len(prompts), 1))

    recs: list[Record] = []
    for r, raw, p, o, ni in zip(rows, raws, prompts, outs, n_in):
        pred, ok, hit = score_one(o, r["target"])
        n_out = len(tok(o, add_special_tokens=False)["input_ids"]) if tok is not None else 0
        recs.append(Record(
            probe="g4_bbh", dataset=name, item_id=sha256_text(r["input"])[:12],
            input_hash=sha256_text(p)[:16], prompt_version=pv, model=backend.name,
            condition=condition, gold=str(r["target"]), raw_output=o, pred=pred,
            parse_ok=ok, score=1.0 if hit else 0.0,
            n_input_tokens=ni, latency_ms=dt,
            extra={
                "task": name,
                "truncated": bool(tok is not None and n_out >= max_new_tokens - 1),
                "n_output_tokens": n_out,
                "chat_wrapped": p != raw,
                "hit": hit,
                "loose": bool(canon(r["target"]) and
                              canon(r["target"]) in canon(o or "")),
                "shots": shots,
                "extra_exemplar_ids": extra_ids,
            },
        ))
    return recs


def task_stats(recs: list[Record], cfg: dict, seed: int) -> dict:
    ok = [1.0 if r.extra.get("hit") else 0.0 for r in recs]
    parsed = [r for r in recs if r.parse_ok]
    acc = sum(ok) / len(ok) if ok else float("nan")
    acc_cond = (
        sum(1.0 for r in parsed if r.extra.get("hit")) / len(parsed) if parsed else float("nan")
    )
    _, lo, hi = bootstrap_ci(
        ok, int(cfg["stats"]["bootstrap_n"]), float(cfg["stats"]["ci_level"]), seed)
    trunc = sum(1 for r in recs if r.extra.get("truncated"))
    n_out = [int(r.extra.get("n_output_tokens") or 0) for r in recs]
    return {
        "n": len(recs), "acc": acc, "acc_ci": [lo, hi],
        "acc_cond": acc_cond,
        "parse_rate": (len(parsed) / len(recs)) if recs else float("nan"),
        "truncated": trunc,
        "trunc_rate": (trunc / len(recs)) if recs else float("nan"),
        "mean_in_tok": round(sum(r.n_input_tokens for r in recs) / len(recs)) if recs else 0,
        "mean_out_tok": round(sum(n_out) / len(n_out)) if n_out else 0,
    }


def records_from_parquet(path: Path) -> list[Record]:
    import pandas as pd

    df = pd.read_parquet(path)
    recs: list[Record] = []
    for row in df.to_dict(orient="records"):
        extra = row.get("extra") or {}
        if isinstance(extra, str):
            extra = json.loads(extra) if extra else {}

        def _missing(v: object) -> bool:
            return v is None or (isinstance(v, float) and v != v)

        gold = row.get("gold")
        pred = row.get("pred")
        score = row.get("score")
        raw = row.get("raw_output")
        recs.append(Record(
            probe=str(row["probe"]), dataset=str(row["dataset"]), item_id=str(row["item_id"]),
            input_hash=str(row["input_hash"]), prompt_version=str(row["prompt_version"]),
            model=str(row["model"]), condition=str(row["condition"]),
            gold=None if _missing(gold) else str(gold),
            raw_output="" if _missing(raw) else str(raw),
            pred=None if _missing(pred) else str(pred),
            parse_ok=bool(row.get("parse_ok")),
            score=None if _missing(score) else float(score),
            n_input_tokens=int(row.get("n_input_tokens") or 0),
            latency_ms=int(row.get("latency_ms") or 0),
            extra=extra if isinstance(extra, dict) else {},
        ))
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--config", default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="每任务条数（调试用）")
    ap.add_argument("--tasks", default=None, help="逗号分隔，只跑部分子任务")
    ap.add_argument("--shots", type=int, choices=(0, 1, 3, 5), default=3,
                    help="0 = 只留任务说明；1 = 第 1 个官方示例；"
                         "3 = 官方 3-shot CoT；5 = 官方 3 条再加 2 条标准答案。"
                         "抽样 seed 相同，可配对。")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    cfg_path = args.config or (root / "configs" / "g4_bbh.yaml")
    cfg = load_config(root, cfg_path if Path(cfg_path).exists() else None)
    s = cfg["sampling"]["stratification"]["g4_bbh"]
    seed = int(cfg["sampling"]["seed"])
    # 0-shot / 3-shot 的版本串保持不变，已落盘的作业靠它做断点续跑。
    suffix = {0: "-chat-0shot", 1: "-chat-k1", 3: "-chat", 5: "-chat-k5"}[args.shots]
    pv = "g4bbh-" + str(cfg.get("version", "1.0")) + suffix

    n_per = int(args.limit or s.get("n_per_task", 100))
    # k=1 / k=5 默认只跑筛选后的 6 个任务。0-shot / 3-shot 仍是全表。
    tasks = list(FILTERED_TASKS if args.shots in (1, 5) else CONFIGS)
    if args.tasks:
        want = [t.strip() for t in args.tasks.split(",")]
        allowed = FILTERED_TASKS if args.shots in (1, 5) else CONFIGS
        tasks = [t for t in want if t in allowed]
        refused = [t for t in want if t not in allowed]
        if refused:
            print(f"[bbh] shots={args.shots} refusing tasks outside the dataset: {refused}")
            return 2
    if not tasks:
        print("[bbh] no tasks selected")
        return 2

    if not args.mock:
        missing = preflight_cache(tasks)
        if missing:
            print(f"[bbh] cache missing {len(missing)}/{len(tasks)} — 模型未加载", flush=True)
            for line in missing:
                print("  " + line, flush=True)
            print("BBH_CACHE_MISSING")
            return 2
        print(f"[bbh] cache ok ({len(tasks)} configs)", flush=True)

    tgt = cfg["models"]["target"]
    backend = MockBackend() if args.mock else HFBackend(
        tgt.get("path", tgt["hf_id"]), dtype=tgt.get("dtype", "bfloat16"),
        enable_thinking=bool(tgt.get("enable_thinking", False)),
        text_only=bool(tgt.get("text_only", True)),
    )

    default_out = {0: "g4_bbh_0shot", 1: "g4_bbh_k1", 3: "g4_bbh", 5: "g4_bbh_k5"}[args.shots]
    out_dir = ensure_dir(args.out or Path(cfg["paths"]["results"]) / default_out)
    task_dir = ensure_dir(out_dir / "tasks")
    max_new = int(s.get("max_new_tokens", 1024))
    batch = int(s.get("batch_size", 8))

    all_recs: list[Record] = []
    per_config: dict[str, dict] = {}
    aborted = False

    print(f"[bbh] tasks={len(tasks)} n_per_task={n_per} shots={args.shots} "
          f"max_new={max_new} batch={batch} prompt={pv}", flush=True)

    for i, name in enumerate(tasks):
        cached = task_dir / f"{name}.parquet"
        recs: list[Record] | None = None
        if cached.exists():
            loaded = records_from_parquet(cached)
            if (len(loaded) >= n_per and loaded
                    and loaded[0].prompt_version == pv):
                recs = loaded[:n_per]
                print(f"  {name}: resume {len(recs)} rows", flush=True)
        if recs is None:
            recs = run_task(
                backend, name, n_per, seed, max_new, batch, pv, args.mock, shots=args.shots)
            write_parquet(cached, recs)
        all_recs.extend(recs)
        st = task_stats(recs, cfg, seed)
        per_config[name] = st
        print(f"  {name:42s} acc={st['acc']:.3f} [{st['acc_ci'][0]:.3f},{st['acc_ci'][1]:.3f}] "
              f"parse={st['parse_rate']:.3f} cond={st['acc_cond']:.3f} "
              f"trunc={st['truncated']:3d} ({st['trunc_rate']:.2f}) "
              f"out_tok={st['mean_out_tok']} in_tok={st['mean_in_tok']}", flush=True)
        if i == 0 and st["trunc_rate"] >= ABORT_TRUNC_RATE:
            print(f"ABORT {name} trunc_rate={st['trunc_rate']:.2f} >= {ABORT_TRUNC_RATE}. "
                  "生成仍顶满预算，停止后续任务。", flush=True)
            aborted = True
            break

    # ---- 汇总：macro-23（官方口径）与 macro-27 ----
    def macro_of(names: list[str]) -> tuple[float, list[float]]:
        vals = [per_config[t]["acc"] for t in names if t in per_config]
        return (sum(vals) / len(vals) if vals else float("nan")), vals

    grouped: dict[str, list[str]] = {}
    consumed: set[str] = set()
    for g, members in GROUPS.items():
        grouped[g] = [t for t in members if t in per_config]
        consumed.update(grouped[g])
    for t in per_config:
        if t not in consumed:
            grouped[t] = [t]

    task_level: dict[str, float] = {}
    for g, members in grouped.items():
        if not members:
            continue
        task_level[g] = sum(per_config[t]["acc"] for t in members) / len(members)

    macro23 = sum(task_level.values()) / len(task_level) if task_level else float("nan")
    macro27, _ = macro_of(list(per_config.keys()))
    total_n = sum(v["n"] for v in per_config.values())
    total_parse = sum(v["parse_rate"] * v["n"] for v in per_config.values()) / max(total_n, 1)

    # 难度分布：决定能否组成 8 任务子集
    band_lo, band_hi = float(s.get("band_lo", 0.30)), float(s.get("band_hi", 0.80))
    sat_hi = float(s.get("saturated_hi", 0.85))
    in_band = sorted([t for t, v in per_config.items() if band_lo <= v["acc"] <= band_hi],
                     key=lambda t: per_config[t]["acc"])
    saturated = sorted([t for t, v in per_config.items() if v["acc"] > sat_hi],
                       key=lambda t: -per_config[t]["acc"])
    floored = sorted([t for t, v in per_config.items() if v["acc"] < 0.20],
                     key=lambda t: per_config[t]["acc"])

    summary = {
        "probe": "g4_bbh",
        "prompt_version": pv,
        "model": backend.name,
        "protocol": {0: "0shot_chat", 1: "1shot_cot_chat",
                     3: "3shot_cot_chat", 5: "5shot_nested_chat"}[args.shots],
        "shots": args.shots,
        "aborted_on_truncation": aborted,
        "complete": (not aborted) and len(per_config) == len(tasks),
        "n_per_task": n_per,
        "per_config": per_config,
        "macro_23": macro23,
        "macro_27": macro27,
        "task_level": task_level,
        "overall_parse_rate": total_parse,
        "bands": {
            "band": [band_lo, band_hi],
            "in_band": in_band, "n_in_band": len(in_band),
            "saturated": saturated, "n_saturated": len(saturated),
            "floored": floored, "n_floored": len(floored),
        },
        "gates": {
            "bbh_macro23_in_band": {
                "value": macro23,
                "pass": bool(band_lo <= macro23 <= sat_hi),
            },
            "bbh_parse_rate": {
                "value": total_parse,
                "pass": bool(total_parse >= float(s.get("min_parse_rate", 0.90))),
            },
            "bbh_enough_tasks_in_band": {
                "value": len(in_band),
                "pass": bool(len(in_band) >= int(s.get("min_tasks_in_band", 8))),
            },
        },
        "all_pass": None,
    }
    summary["all_pass"] = bool(
        summary["complete"] and all(g["pass"] for g in summary["gates"].values())
    )

    write_parquet(out_dir / "bbh.parquet", all_recs)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 人读表格，直接进日志
    print("\n=== 分任务（按 acc 升序）===")
    for t in sorted(per_config, key=lambda x: per_config[x]["acc"]):
        v = per_config[t]
        flag = "饱和" if v["acc"] > sat_hi else ("地板" if v["acc"] < 0.20 else "带内")
        print(f"  {t:42s} {v['acc']:.3f}  parse={v['parse_rate']:.3f}  {flag}")
    print(f"\nmacro_23={macro23:.4f}  macro_27={macro27:.4f}  "
          f"parse={total_parse:.4f}  in_band={len(in_band)}")
    print(json.dumps(summary["gates"], ensure_ascii=False, indent=2))
    print(f"-> {out_dir}  ({len(all_recs)} records)")
    if aborted or not summary["complete"]:
        print("BBH_INCOMPLETE")
        return 3
    print("BBH_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
