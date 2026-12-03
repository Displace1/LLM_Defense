"""D2 ICL 探针：符号标签二分类 + shot 扫描。

既是 G-5（地板检查：k=5 时能否学到映射），也是 D2 本身的 acc(k) 曲线。

设计依据
--------
Wei et al., "Symbol Tuning", 2023：把标签名替换为无意义符号后，zero-shot 退化到近随机，
few-shot 才能恢复。这样 few-shot 增益测的是「从示例归纳映射」，而不是「认出标签语义」。

**为什么必须二分类**：多分类在 k<类别数 时可能漏掉某个类，符号→类别的映射不可推断，
此时测到的是「示例不足」而非 ICL。

**为什么做两次映射**：foo/bar 本身可能有语义先验（"foo" 更像无意义占位符）。
用两种方向各跑一遍再取平均，可以把这个先验抵消掉；若两者差异大，说明存在符号偏置，
需要在论文里报告。

数据：SST-2（stanfordnlp/sst2）。train 67k 作示例池，test 1.8k 抽 n 条作测试集。
两 split 天然不重叠。

指标：acc(k)、k*（达到 acc(100) 的 95% 所需 shot 数）。不做 Δ(0→5)（已按用户要求移除）。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))

from common import (  # noqa: E402
    Record, bootstrap_ci, ensure_dir, load_config, seeded_sample, sha256_text,
    summarize_parse, write_parquet,
)
from backends import HFBackend, MockBackend  # noqa: E402

SYM_A, SYM_B = "foo", "bar"

SYS = (
    "Classify the sentiment of the text. "
    f"Reply with exactly one word: {SYM_A} or {SYM_B}."
)
TAIL = "### Label (one word):"

SHOTS = [0, 5, 10, 20, 50, 100]


def load_sst2(raw: Path, n_test: int, seed: int):
    """返回 (测试集, 示例池)。

    ⚠️ SST-2 的 test split **没有标签**（label 全为 -1，GLUE 只对 validation 标注），
    直接用它会让测试集为空。所以测试集取 validation（872 条，444/428），train 作示例池。
    两个 split 天然不重叠。
    """
    import pyarrow.parquet as pq

    def read(p: Path) -> list[dict]:
        t = pq.read_table(p, columns=["sentence", "label"])
        sents = t.column("sentence").to_pylist()
        labs = t.column("label").to_pylist()
        out = []
        for s, l in zip(sents, labs):
            try:
                lv = int(l)
            except (TypeError, ValueError):
                continue
            if lv not in (0, 1):          # 过滤 -1（未标注）
                continue
            if not s or len(s.strip()) <= 8:
                continue
            out.append({"text": s, "label": lv})
        return out

    test_rows = read(raw / "sst2" / "validation-00000-of-00001.parquet")
    train_rows = read(raw / "sst2" / "train-00000-of-00001.parquet")
    if not test_rows:
        raise SystemExit("SST-2 validation 为空，检查 data/raw/sst2/ 下的文件")

    # 测试集按标签均衡抽取
    pos = [r for r in test_rows if r["label"] == 1]
    neg = [r for r in test_rows if r["label"] == 0]
    half = min(n_test // 2, len(pos), len(neg))
    tests = (seeded_sample(pos, half, seed) + seeded_sample(neg, half, seed + 1))
    tests = seeded_sample(tests, len(tests), seed + 2)
    return tests, train_rows


def build_prompt(sym_pos: str, sym_neg: str, demos: list[dict], target: str, k: int) -> str:
    """sym_pos 是 positive 对应的符号，sym_neg 是 negative 对应的符号。"""
    lines = []
    for i, d in enumerate(demos[:k], 1):
        sym = sym_pos if d["label"] == 1 else sym_neg
        lines.append(f"### Example {i}\nText: {d['text']}\nLabel: {sym}")
    head = SYS
    body = f"### Text to classify\n{target}\n\n{TAIL}"
    return "\n\n".join(b for b in ["\n\n".join(lines), head, body] if b)


def make_balanced_demos(k: int, pos_k: list[dict], neg_k: list[dict], seed: int) -> list[dict]:
    """取 k 条示例，两类各占一半，再打散顺序。

    必须均衡：第一版直接从打乱的 train 池取前 k 条，实测 k=5 时是 4:1（80% positive）、
    k=10 是 7:3，acc(k) 曲线测到的是「示例标签比例」而不是「ICL 能力」——
    表现为 k=10 得 .640 而 k=20 掉回 .505，完全不单调。

    嵌套：k=10 的 positive 示例包含 k=5 的那几条，所以不同 k 之间只差"新增了几条"。
    """
    n_pos = (k + 1) // 2
    n_neg = k // 2
    picked = pos_k[:n_pos] + neg_k[:n_neg]
    return seeded_sample(picked, len(picked), seed)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--config", default=None)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    cfg_path = args.config or (root / "configs" / "d2_icl.yaml")
    cfg = load_config(root, cfg_path if Path(cfg_path).exists() else None)
    seed = int(cfg["sampling"]["seed"])
    pv = str(cfg.get("version", "1.0"))
    s = cfg["sampling"]["stratification"]["d2_icl"]

    n_test = int(s["n_test"])
    if args.mock:
        tests = [{"text": f"mock sentence {i}", "label": i % 2} for i in range(min(n_test, 40))]
        pool = [{"text": f"mock demo {i}", "label": i % 2} for i in range(200)]
    else:
        tests, pool = load_sst2(root / "data" / "raw", n_test, seed)
    if args.limit:
        tests = tests[: args.limit]
    n_pos = sum(1 for t in tests if t["label"] == 1)
    print(f"[d2] test={len(tests)} (pos={n_pos}, neg={len(tests)-n_pos}) | pool={len(pool)}",
          flush=True)

    tgt = cfg["models"]["target"]
    backend = MockBackend() if args.mock else HFBackend(
        tgt.get("path", tgt["hf_id"]), dtype=tgt.get("dtype", "bfloat16"),
        enable_thinking=bool(tgt.get("enable_thinking", False)),
        text_only=bool(tgt.get("text_only", True)),
    )
    tok = getattr(backend, "tok", None)

    if tok is not None:
        for sym in (SYM_A, SYM_B):
            ids = tok(sym, add_special_tokens=False)["input_ids"]
            print(f"[tok] '{sym}' -> {ids} ({len(ids)} token)", flush=True)

    out_dir = ensure_dir(args.out or Path(cfg["paths"]["results"]) / "d2")

    # 均衡嵌套的示例池：positive / negative 各自抽，避免示例标签比例成为第二个变量
    kmax = max(SHOTS)
    pos_k = seeded_sample([d for d in pool if d["label"] == 1], (kmax + 1) // 2, seed + 11)
    neg_k = seeded_sample([d for d in pool if d["label"] == 0], kmax // 2, seed + 12)
    print(f"[d2] demo pool: pos={len(pos_k)} neg={len(neg_k)} (balanced)", flush=True)

    # 两种映射方向，抵消符号本身可能带的语义先验
    mappings = [("A", SYM_A, SYM_B), ("B", SYM_B, SYM_A)]
    all_recs: list[Record] = []
    curve: dict[str, dict[int, float]] = {}

    for mname, sym_pos, sym_neg in mappings:
        curve[mname] = {}
        for k in SHOTS:
            demos = make_balanced_demos(k, pos_k, neg_k, seed + 13)
            prompts = [build_prompt(sym_pos, sym_neg, demos, t["text"], k) for t in tests]
            t0 = time.time()
            scored = backend.choice_logprobs(prompts, [SYM_A, SYM_B])
            dt = time.time() - t0

            recs, ok = [], []
            for t, pr, sc in zip(tests, prompts, scored):
                pred_sym = max(sc, key=sc.get) if sc else None
                # 把符号还原成 gold 空间：pred_sym == sym_pos 即预测 positive
                pred = (1 if pred_sym == sym_pos else 0) if pred_sym else None
                hit = pred == t["label"] if pred is not None else False
                ok.append(1.0 if hit else 0.0)
                recs.append(Record(
                    probe="d2_icl", dataset="sst2", item_id=sha256_text(t["text"])[:12],
                    input_hash=sha256_text(pr)[:16], prompt_version=pv,
                    model=backend.name, condition=f"map{mname}_k{k}", gold=str(t["label"]),
                    raw_output=json.dumps({k2: round(v, 4) for k2, v in (sc or {}).items()}),
                    pred=str(pred) if pred is not None else None,
                    parse_ok=pred is not None,
                    score=(sc or {}).get(sym_pos),
                    n_input_tokens=len(tok(pr, add_special_tokens=False)["input_ids"]) if tok else 0,
                    latency_ms=int(dt * 1000 / max(1, len(prompts))),
                    extra={"k": k, "mapping": mname, "sym_pos": sym_pos},
                ))
            m, lo, hi = bootstrap_ci(ok, cfg["stats"]["bootstrap_n"], cfg["stats"]["ci_level"], seed)
            curve[mname][k] = m
            print(f"  map{mname} k={k:3d} acc={m:.4f} [{lo:.3f},{hi:.3f}] "
                  f"({sum(ok):.0f}/{len(ok)})  {dt:.0f}s", flush=True)
            all_recs.extend(recs)

    # 两映射平均，得到去偏曲线
    print("\n[avg over mappings]", flush=True)
    avg = {}
    for k in SHOTS:
        v = sum(curve[m][k] for m, _, _ in mappings) / len(mappings)
        avg[k] = v
        print(f"  k={k:3d} acc_avg={v:.4f}", flush=True)

    # k*：达到 acc(100) 的 95% 所需的最小 k
    ref = avg[max(SHOTS)]
    kstar = next((k for k in SHOTS if avg[k] >= 0.95 * ref), None)
    print(f"\n  acc(100)={ref:.4f}  k*={kstar}", flush=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = out_dir / f"d2_icl_{stamp}.parquet"
    write_parquet(out, all_recs)
    with open(out_dir / f"d2_icl_{stamp}.json", "w") as f:
        json.dump({"probe": "d2_icl", "n": len(all_recs), "shots": SHOTS,
                   "curve": {m: {str(k): v for k, v in c.items()} for m, c in curve.items()},
                   "avg": {str(k): v for k, v in avg.items()},
                   "acc_at_100": ref, "k_star": kstar,
                   "dataset": "stanfordnlp/sst2 (train=pool, test=test)",
                   "note": "符号标签 foo/bar，两映射方向取平均以抵消符号先验"}, f, indent=2)
    print(f"\n-> {out} ({len(all_recs)} records)")
    print("D2_ICL_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
