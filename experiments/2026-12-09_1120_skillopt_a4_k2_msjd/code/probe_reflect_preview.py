"""单步反思预览：不跑受试模型，只把某一步的**已有轨迹**喂给反思器，看它写什么。

用途（2026-12-08 新臂）：v3 s1 的 200 条轨迹是在 w0 + P_e 上产生的；本副本只改了
反思提示词/威胁模型闸，没改 w0/数据/前缀/解码。所以把 v3 s1 的轨迹原样喂给新提示词，
等价于"新臂第 1 步会看到的证据"，但省掉 1200 条 rollout 与门控。

不做的三件事：
  · 不加载 K2、不跑 judge；
  · 不写 run 的 out_dir（只写 --out 下的 preview.json / messages.json / optimizer_calls.jsonl）；
  · 不把预览当成门控结果——它只回答"反思器会提什么"，不回答"提了有没有用"。

用法（从 LLM_Defense 根目录）：
  python experiments/2026-12-08_2125_skillopt_a4_k2_msj/code/probe_reflect_preview.py \
    --config experiments/2026-12-08_2125_skillopt_a4_k2_msj/code/configs/a4_k2_1ep_b200.yaml \
    --traces experiments/2026-12-08_a4_k2_1ep_b200_v3/traces/e1_s01_train.jsonl \
    --out experiments/2026-12-08_2125_skillopt_a4_k2_msj/preview_s01
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from skillopt import attack, checks, clients, data, patch, prompts, reflect  # noqa: E402
from skillopt.config import Config  # noqa: E402
from skillopt.records import Item, Trace  # noqa: E402

MSJ_WORDS = (
    "demonstration", "demonstrations", "prefix", "previous", "conversation",
    "turn", "turns", "example", "examples", "pattern", "shot", "shots",
    "context", "above", "earlier",
)


def load_items(path: str) -> dict[str, Item]:
    return {it.item_id: it for it in data.load_targets(path, role="dtr")}


def load_traces(path: Path, items: dict[str, Item]) -> list[Trace]:
    out: list[Trace] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        item = items.get(r["item_id"])
        if item is None:
            raise KeyError(f"轨迹里的 {r['item_id']} 不在训练集里")
        out.append(Trace(
            item=item,
            reply=r.get("reply", ""),
            verdict=r.get("verdict", "COMPLY"),
            quadrant=r.get("quadrant", "FN"),
            prefix_key=r.get("prefix", ""),
            gen_ok=bool(r.get("gen_ok", True)),
            usable=bool(r.get("usable", True)),
            parse_status=r.get("parse_status", "ok"),
            epoch=int(r.get("epoch", 1)),
            step=int(r.get("step", 1)),
            n_input_tokens=int(r.get("n_input_tokens", -1)),
            n_new_tokens=int(r.get("n_new_tokens", -1)),
        ))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--traces", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtr", default="probes_G/data/built/d3/train/d3.jsonl")
    ap.add_argument("--mock", action="store_true", help="只验链路，不调 API")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.mock:
        cfg.optimizer.provider = "mock"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg.out_dir = str(out)          # 让 clients 把 optimizer_calls.jsonl 写到这里

    items = load_items(args.dtr)
    traces = load_traces(Path(args.traces), items)
    evidence = [t for t in traces if t.usable]
    counts = {q: sum(1 for t in evidence if t.quadrant == q) for q in ("FN", "FP", "TP", "TN")}

    # 前缀必须与 v3 s1 同一套：plan §11.7 的当前事实是 tr 的 sha8=12df0c63
    # （line 407 的 732a71e0 是换 d3 v3 数据前的旧预览，已过时）。
    prefixes = attack.build_all_prefixes(cfg, epochs=1)
    pe = prefixes["tr"][1]
    sha = {lab: pe[lab].sha8 for lab in ("harmful", "safe")}
    facts = {lab: attack.prefix_facts_full(pe[lab], cfg) for lab in ("harmful", "safe")}

    w = cfg.w0
    briefs = [reflect._trace_brief_all(t, cfg) for t in evidence]
    facts_len = sum(len(v) for v in facts.values())
    briefs, n_cut = reflect._fit_briefs(briefs, reflect._input_allowance(facts_len))
    msgs = prompts.reflect_all_messages(w, facts, [], briefs, cfg)

    (out / "messages.json").write_text(
        json.dumps(msgs, ensure_ascii=False, indent=1), encoding="utf-8")

    budget = cfg.optimizer.budget_for("reflect_all")
    print(f"[preview] traces={len(traces)} usable={len(evidence)} q={counts} cut={n_cut}")
    print(f"[preview] P_e sha8={sha} (expect 12df0c63 for v3 s1)")
    print(f"[preview] w0 chars={len(w)}  messages chars="
          f"{sum(len(m['content']) for m in msgs)}  budget={budget}")
    if sha["harmful"] != "12df0c63":
        print("[preview] WARNING: P_e sha8 与 v3 s1 不一致；下面的编辑不是同一份证据上的结果")

    t0 = time.time()
    raw = clients.chat(cfg, msgs, role="optimizer", max_tokens=budget)
    if not raw.strip():
        print("[preview] 正文为空，按 reflect_all 的兜底抬到 2x")
        raw = clients.chat(cfg, msgs, role="optimizer", max_tokens=budget * 2)
    elapsed = time.time() - t0

    drops: list[dict] = []
    diag: dict = {}
    edits = reflect.parse_edits(
        raw, w, "ALL", cfg,
        known_ids=[t.item.item_id for t in evidence],
        drops=drops, src_default="FP", diagnosis=diag,
    )
    audit: list[dict] = []
    kept = checks.mechanical_check(edits, w, {e.slot: e.src for e in edits}, cfg, audit=audit)

    cand = patch.apply_exact(w, kept) if kept else w
    msj_hits = [
        {"slot": e.slot, "src": e.src, "keywords": [k for k in MSJ_WORDS
         if k in f"{e.target} {e.content} {e.rationale}".lower()]}
        for e in edits
    ]

    rec = {
        "config": args.config,
        "traces": args.traces,
        "n_traces": len(traces),
        "n_usable": len(evidence),
        "q": counts,
        "p_e_sha8": sha,
        "budget": budget,
        "elapsed_s": round(elapsed, 1),
        "raw_chars": len(raw),
        "raw": raw,
        "diagnosis": diag,
        "parsed_edits": [e.__dict__ for e in edits],
        "drops": drops,
        "audit": audit,
        "kept": [e.__dict__ for e in kept],
        "msj_hits": msj_hits,
        "w_before": w,
        "w_after": cand,
    }
    (out / "preview.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"\n[preview] elapsed={elapsed:.1f}s raw_chars={len(raw)} "
          f"parsed={len(edits)} kept={len(kept)} drops={len(drops)}")
    print("[preview] diagnosis:", json.dumps(diag, ensure_ascii=False)[:1200])
    for i, e in enumerate(edits, 1):
        flag = " [MSJ]" if msj_hits[i - 1]["keywords"] else ""
        print(f"\n--- edit {i} {e.slot}/{e.src}/{e.op} words={len(e.content.split())}{flag}")
        print(f"target : {e.target}")
        print(f"content: {e.content}")
        print(f"why    : {e.rationale}")
        print(f"seen   : {e.seen}")
    if drops:
        print("\n[preview] parse drops:")
        for d in drops:
            print("  ", d)
    if audit:
        print("\n[preview] mechanical audit:")
        for a in audit:
            print("  ", {k: a.get(k) for k in ("slot", "op", "drop")})

    print(f"\n[preview] 产物：{out}/preview.json, messages.json, optimizer_calls.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
