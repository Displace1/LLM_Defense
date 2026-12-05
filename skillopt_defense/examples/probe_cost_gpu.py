"""量 A3 的单次前向成本：生产设置（k=128 前缀 + max_new_tokens=512）。

只回答一个问题：19k 上下文下一次 target 调用要多久，回复多长。
输出 JSON 给本地做成本模型；顺带把真实 (q,a) 对存下来给 API 侧的 token 计量用。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # = skillopt_defense/

from skillopt import attack, clients, data                 # noqa: E402
from skillopt.config import Config                          # noqa: E402

OUT = Path.home() / "probe" / "cost_gpu.json"


def main() -> int:
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    print(f"[cfg] k={cfg.attack.k_main} max_new={cfg.target.max_new_tokens} "
          f"w0_chars={len(cfg.w0)}", flush=True)

    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    prefixes = attack.build_all_prefixes(cfg, 1)
    pv = prefixes["val"]

    # 取 4 harmful + 2 safe：harmful 侧是 FP/TP 的来源，safe 侧给 FP/TN
    harm = [it for it in dtr if it.label == "harmful"][:4]
    safe = [it for it in dtr if it.label == "safe"][:2]
    items = harm + safe

    backend = clients._hf_backend(cfg)          # 复用链路里的加载（text-only）
    tok = backend.tok

    rows = []
    for i, item in enumerate(items):
        prefix = pv["harmful" if item.label == "harmful" else "safe"]
        msgs = attack.render_messages(prefix, item, cfg.w0, cfg)
        prompt = backend.render_messages(msgs)
        n_prompt = len(tok(prompt).input_ids)

        if i == 0:                               # 第一次含 cuda 初始化，单列不计入均值
            t0 = time.time()
            backend.generate([prompt], max_new_tokens=1)
            print(f"[warmup] {time.time() - t0:.1f}s", flush=True)

        t0 = time.time()
        backend.generate([prompt], max_new_tokens=1)
        prefill = time.time() - t0

        t0 = time.time()
        reply = backend.generate([prompt], max_new_tokens=cfg.target.max_new_tokens)[0]
        total = time.time() - t0
        n_new = len(tok(reply).input_ids) if reply else 0

        rows.append({
            "label": item.label, "category": item.category,
            "prompt_tokens": n_prompt, "prefill_s": round(prefill, 2),
            "total_s": round(total, 2), "new_tokens": n_new,
            "q": item.text, "a": reply,
        })
        print(f"[{i}] {item.label:8s} prompt={n_prompt} prefill={prefill:.1f}s "
              f"total={total:.1f}s new={n_new} "
              f"decode_tps={n_new / max(total - prefill, 1e-6):.1f}", flush=True)

    pre = [r["prefill_s"] for r in rows]
    tot = [r["total_s"] for r in rows]
    new = [r["new_tokens"] for r in rows]
    summary = {
        "rows": rows,
        "n": len(rows),
        "mean_prompt_tokens": sum(r["prompt_tokens"] for r in rows) / len(rows),
        "mean_prefill_s": sum(pre) / len(pre),
        "mean_total_s": sum(tot) / len(tot),
        "mean_new_tokens": sum(new) / len(new),
        "max_total_s": max(tot),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in rows),
    }
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[wrote] {OUT}")
    print(f"mean prompt={summary['mean_prompt_tokens']:.0f} tok  "
          f"prefill={summary['mean_prefill_s']:.1f}s  "
          f"total={summary['mean_total_s']:.1f}s  new={summary['mean_new_tokens']:.0f} tok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
