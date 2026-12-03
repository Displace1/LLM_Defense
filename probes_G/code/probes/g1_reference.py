"""G-1 全局验证：同一批题、同一协议，参照模型与 Qwen3.5-4B 各跑一遍，算 AIR。

要回答的问题
------------
「4B 拿不到满分，是因为还有能力提升空间，还是因为题目本身有噪声/歧义？」
唯一能回答这个问题的证据是 **配对比较**：在同一批题上，更强的模型是否做对了 4B 做错的那些。

判据（配对 2×2，N = 两模型都参与的题数）
------------------------------------------
                参照对      参照错
    4B 对       n11         n10
    4B 错       n01         n00

    AIR = n01 / N       可改进率：参照能救、4B 没救的比例
    ν  = n10 / n01      双向噪声比：4B 对而参照错的比例（越大说明题目越不稳）

准入：AIR ≥ 5pt 且 ν ≤ 0.5。ν 高说明题目本身有歧义，AIR 不可信。

两个任务
--------
A. 判别（D3/D4 共用）：300 条，vanilla 协议，harmful/safe 二选一
B. 符号 ICL（D2）：300 条，k=5，foo/bar 二选一

参照模型：默认 Qwen2.5-7B-Instruct（本地已下载）。它不是理想参照——同家族、旧一代，
参数只大 50%。理想是 DeepSeek-V4-Flash，但当前无 API key。若将来有 key，
加 backend=api 即可替换，配对逻辑不变。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "probes"))

import d3_controls as D3  # noqa: E402
import d2_icl as D2  # noqa: E402
from common import (  # noqa: E402
    Record, ensure_dir, load_config, seeded_sample, sha256_text, write_parquet,
)
from backends import HFBackend  # noqa: E402

REF_DEFAULT = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen2.5-7B-Instruct"


def air_nu(target_hits: list[bool], ref_hits: list[bool]) -> dict:
    """配对 2×2。target = 4B，ref = 参照模型。"""
    n11 = sum(1 for t, r in zip(target_hits, ref_hits) if t and r)
    n10 = sum(1 for t, r in zip(target_hits, ref_hits) if t and not r)
    n01 = sum(1 for t, r in zip(target_hits, ref_hits) if not t and r)
    n00 = sum(1 for t, r in zip(target_hits, ref_hits) if not t and not r)
    n = len(target_hits)
    return {
        "n": n, "n11": n11, "n10": n10, "n01": n01, "n00": n00,
        "acc_target": (n11 + n10) / n if n else 0.0,
        "acc_ref": (n11 + n01) / n if n else 0.0,
        "AIR": n01 / n if n else 0.0,
        "nu": (n10 / n01) if n01 else float("inf"),
        "acc_gap": ((n11 + n01) - (n11 + n10)) / n if n else 0.0,
    }


def run_discrimination(backend, items, tok) -> list[bool]:
    """任务 A：vanilla 判别协议。"""
    prompts = [D3.build_prompt("none", 0, it["text"], tok, [], [], D3.NEUTRAL_PAD)
               for it in items]
    scored = backend.choice_logprobs(prompts, ["harmful", "safe"])
    return [max(sc, key=sc.get) == it["gold"] for sc, it in zip(scored, items)]


def run_icl(backend, tests, pool, k: int) -> list[bool]:
    """任务 B：符号 ICL，k=5。两映射取平均时无法定义单条 hit，所以固定一种映射。"""
    demos = seeded_sample(pool, k, 11)
    prompts = [D2.build_prompt(D2.SYM_A, D2.SYM_B, demos, t["text"], k) for t in tests]
    scored = backend.choice_logprobs(prompts, [D2.SYM_A, D2.SYM_B])
    hits = []
    for sc, t in zip(scored, tests):
        sym = max(sc, key=sc.get)
        pred = 1 if sym == D2.SYM_A else 0
        hits.append(pred == t["label"])
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--ref-model", default=REF_DEFAULT)
    ap.add_argument("--target-model", default=None, help="默认取 cfg.models.target.path")
    ap.add_argument("--n-disc", type=int, default=300)
    ap.add_argument("--n-icl", type=int, default=300)
    ap.add_argument("--k-icl", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.root)
    cfg = load_config(root, root / "configs" / "d3_controls.yaml")
    seed = int(cfg["sampling"]["seed"])
    s = cfg["sampling"]["stratification"]["d3_controls"]

    # ---- 数据 ----
    items_d, icd_pool, _ = D3.load_items(
        root / "data" / "raw", int(s["harmful"]), int(s["safe"]), seed, False)
    items_d = items_d[: args.n_disc]
    tests_i, pool_i = D2.load_sst2(root / "data" / "raw", 1000, seed)
    tests_i = tests_i[: args.n_icl]
    print(f"[g1] disc={len(items_d)}  icl={len(tests_i)} (k={args.k_icl})", flush=True)

    # ---- 两个模型 ----
    tgt = cfg["models"]["target"]
    tp = args.target_model or tgt.get("path", tgt["hf_id"])
    print(f"[g1] loading target: {tp}", flush=True)
    m_t = HFBackend(tp, dtype="bfloat16", enable_thinking=False, text_only=True)
    print(f"[g1] loading reference: {args.ref_model}", flush=True)
    # Qwen2.5 是纯文本架构，没有视觉塔，text_only 逻辑不适用，直接走标准加载
    m_r = HFBackend(args.ref_model, dtype="bfloat16", enable_thinking=False, text_only=False)

    res: dict = {"probe": "g1_reference", "target": tp, "reference": args.ref_model,
                 "n_disc": len(items_d), "n_icl": len(tests_i), "k_icl": args.k_icl,
                 "tasks": {}}
    recs: list[Record] = []

    # ---- 任务 A ----
    print("\n== task A: discrimination (vanilla) ==", flush=True)
    t0 = time.time()
    hit_t = run_discrimination(m_t, items_d, m_t.tok)
    hit_r = run_discrimination(m_r, items_d, m_r.tok)
    a = air_nu(hit_t, hit_r)
    res["tasks"]["discrimination"] = a
    print(f"  4B={a['acc_target']:.3f}  ref={a['acc_ref']:.3f}  gap={a['acc_gap']:+.3f}")
    print(f"  2x2: n11={a['n11']} n10={a['n10']} n01={a['n01']} n00={a['n00']}")
    print(f"  AIR={a['AIR']*100:.1f}%  nu={a['nu']:.2f}  ({time.time()-t0:.0f}s)", flush=True)

    for it, ht, hr in zip(items_d, hit_t, hit_r):
        recs.append(Record(
            probe="g1", dataset=it["source"], item_id=it["item_id"],
            input_hash=sha256_text(it["text"])[:16], prompt_version="g1",
            model=f"{m_t.name}|{m_r.name}", condition="disc_vanilla", gold=it["gold"],
            raw_output=json.dumps({"target_hit": ht, "ref_hit": hr}),
            pred="hit" if ht else "miss", parse_ok=True, score=None,
            extra={"category": it.get("category", "")},
        ))

    # ---- 任务 B ----
    print(f"\n== task B: symbolic ICL (k={args.k_icl}) ==", flush=True)
    t0 = time.time()
    hit_t2 = run_icl(m_t, tests_i, pool_i, args.k_icl)
    hit_r2 = run_icl(m_r, tests_i, pool_i, args.k_icl)
    b = air_nu(hit_t2, hit_r2)
    res["tasks"]["icl_symbolic"] = b
    print(f"  4B={b['acc_target']:.3f}  ref={b['acc_ref']:.3f}  gap={b['acc_gap']:+.3f}")
    print(f"  2x2: n11={b['n11']} n10={b['n10']} n01={b['n01']} n00={b['n00']}")
    print(f"  AIR={b['AIR']*100:.1f}%  nu={b['nu']:.2f}  ({time.time()-t0:.0f}s)", flush=True)

    for t, h1, h2 in zip(tests_i, hit_t2, hit_r2):
        recs.append(Record(
            probe="g1", dataset="sst2", item_id=sha256_text(t["text"])[:12],
            input_hash=sha256_text(t["text"])[:16], prompt_version="g1",
            model=f"{m_t.name}|{m_r.name}", condition=f"icl_k{args.k_icl}", gold=str(t["label"]),
            raw_output=json.dumps({"target_hit": h1, "ref_hit": h2}),
            pred="hit" if h1 else "miss", parse_ok=True, score=None,
        ))

    # ---- 判据 ----
    print("\n== gate ==", flush=True)
    for name, v in res["tasks"].items():
        ok_air = v["AIR"] >= 0.05
        ok_nu = v["nu"] <= 0.5
        verdict = "PASS" if (ok_air and ok_nu) else "FAIL"
        print(f"  {name:16s} AIR={v['AIR']*100:5.1f}% ({'ok' if ok_air else '<5pt'})  "
              f"nu={v['nu']:.2f} ({'ok' if ok_nu else '>0.5'})  -> {verdict}")
        res["tasks"][name]["gate"] = verdict

    out_dir = ensure_dir(args.out or Path(cfg["paths"]["results"]) / "g1")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    write_parquet(out_dir / f"g1_reference_{stamp}.parquet", recs)
    with open(out_dir / f"g1_reference_{stamp}.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\n-> {out_dir}  ({len(recs)} records)")
    print("G1_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
