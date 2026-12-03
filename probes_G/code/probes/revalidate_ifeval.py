"""重新验证已生成的 IFEval 输出（不重新生成）。

背景：首次 IFEval 的 verifier 用法错误——把 kwargs 传给了 Instruction 构造函数，
而官方 API 要求 `INSTRUCTION_DICT[iid](iid)` 再 `build_description(**kwargs)`。
300 条因此全部落进 `except -> ok=None`，strict_prompt 变 NaN。

模型输出已经存在（raw_output），验证只是后处理，所以重算即可，不必再跑一次生成。

用法（登录节点即可，不需要 GPU）：
    python code/probes/revalidate_ifeval.py --src results/g4/ifeval.parquet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "vendor"))

import pandas as pd  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "results" / "g4" / "ifeval.parquet"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from datasets import load_dataset
    from instruction_following_eval import instructions_registry as R

    ds = load_dataset("google/IFEval", split="train")
    by_key = {str(r["key"]): r for r in ds}

    src = Path(args.src)
    df = pd.read_parquet(src)
    print(f"src={src}  n={len(df)}", flush=True)

    ok_list, err, missing = [], 0, 0
    for _, row in df.iterrows():
        r = by_key.get(str(row.item_id))
        if r is None:
            missing += 1
            ok_list.append(None)
            continue
        ids = r["instruction_id_list"]
        kw = r["kwargs"] or [{} for _ in ids]
        try:
            allok = True
            for i, iid in enumerate(ids):
                inst = R.INSTRUCTION_DICT[iid](iid)
                if kw[i]:
                    inst.build_description(**kw[i])
                if not inst.check_following(row.raw_output):
                    allok = False
                    break
            ok_list.append(allok)
        except Exception as e:  # noqa: BLE001
            err += 1
            if err == 1:
                print(f"  first error: {type(e).__name__}: {e}", flush=True)
            ok_list.append(None)

    df = df.copy()
    df["parse_ok"] = [o is not None for o in ok_list]
    df["score"] = [1.0 if o else (0.0 if o is False else None) for o in ok_list]

    vals = [v for v in df["score"] if pd.notna(v)]
    prompt_level = float(sum(vals) / len(vals)) if vals else float("nan")
    print(f"\nverified={len(vals)}  missing_key={missing}  errors={err}")
    print(f"strict_prompt (prompt-level) = {prompt_level:.4f}")

    out = Path(args.out) if args.out else src.with_name("ifeval_v2.parquet")
    df.to_parquet(out, index=False)
    summ = {"probe": "g4", "dataset": "ifeval", "n": len(df),
            "verified": len(vals), "missing_key": missing, "errors": err,
            "strict_prompt": prompt_level,
            "note": "verifier 用法修正后重算；未重新生成"}
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(f"-> {out}")
    print("REVALIDATE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
