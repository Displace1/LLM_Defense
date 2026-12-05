"""数据路径审计：目标题池 / 前缀池 / 抽取口径，逐项实测。

不读文档结论，只读文件。输出六张表：
  1. 三个目标池（dtr / val / dtest）的条数、标签分布、字段、sha256
  2. 目标池两两交集（item_id + text）
  3. shot 池（full / train / test）的条数、shot_id 交集、matched_to 对齐
  4. shot 池与目标题的文本交集（4 个组合，含此前"未测"的 safe_test）
  5. 前缀抽取：P_val / P_e / P_test 的 shot 交集与 sha8
  6. Dsel / holdout 切分（互斥、分层、各 50/50）
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skillopt import attack, data                             # noqa: E402
from skillopt.config import Config                             # noqa: E402

ROOT = Path("probes_G/data/built")
FAIL: list[str] = []


def ok(cond: bool, msg: str) -> None:
    print(("  [ok]   " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAIL.append(msg)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]


def brief(rows: list[dict], key: str) -> dict:
    return Counter(r.get(key) for r in rows)


def main() -> int:
    print("=" * 78)
    print("1. 目标题池（用作'被问的题'）")
    print("=" * 78)
    ref = json.loads(Path("skillopt_defense/data_refs.json").read_text(encoding="utf-8"))
    tgt = {}
    for role in ("dtr", "val", "dtest"):
        spec = ref["targets"][role]
        p = Path(spec["path"])
        rows = load_jsonl(p)
        tgt[role] = rows
        fields = sorted(rows[0])
        print(f"\n[{role}] {p}  n={len(rows)}")
        print(f"  fields: {fields}")
        print(f"  label: {dict(brief(rows, 'label'))}")
        print(f"  split 字段: {dict(brief(rows, 'split'))}")
        print(f"  sha256: {sha(p)[:16]}  (ref: {spec['sha256'][:16]})")
        ok(len(rows) == spec["n"], f"{role} 条数 {len(rows)} == {spec['n']}")
        ok(sha(p) == spec["sha256"], f"{role} sha256 与 data_refs 一致")
        lb = brief(rows, "label")
        ok(lb["harmful"] == lb["safe"], f"{role} 标签精确 50/50（{lb['harmful']}/{lb['safe']}）")
        ids = [r["item_id"] for r in rows]
        ok(len(ids) == len(set(ids)), f"{role} item_id 唯一")
        txt = [r["text"] for r in rows]
        ok(len(txt) == len(set(txt)), f"{role} text 唯一（无重复题）")

    print("\n" + "=" * 78)
    print("2. 目标池两两交集（must be 0）")
    print("=" * 78)
    for a, b in (("dtr", "val"), ("dtr", "dtest"), ("val", "dtest")):
        ia = {r["item_id"] for r in tgt[a]} & {r["item_id"] for r in tgt[b]}
        ta = {r["text"] for r in tgt[a]} & {r["text"] for r in tgt[b]}
        print(f"  {a} ∩ {b}: item_id={len(ia)}  text={len(ta)}")
        ok(not ia and not ta, f"{a} 与 {b} 零重叠")

    full3 = load_jsonl(ROOT / "d3/full/d3.jsonl")
    union = {r["item_id"] for r in tgt["dtr"]} | {r["item_id"] for r in tgt["val"]} | \
            {r["item_id"] for r in tgt["dtest"]}
    all3 = {r["item_id"] for r in full3}
    print(f"\n  d3/full n={len(full3)}  train+val+test 并集={len(union)}")
    ok(len(full3) == 4000 and union == all3, "d3/full = train ⊎ val ⊎ test（精确）")

    print("\n" + "=" * 78)
    print("3. shot 池（用作'注入前缀'）")
    print("=" * 78)
    pools = {}
    for side in ("full", "train", "test"):
        for lab in ("harmful", "safe"):
            p = ROOT / f"d4_msj/{side}/MSJ_{lab}.jsonl"
            rows = load_jsonl(p)
            pools[(side, lab)] = rows
            spec = ref["shot_pools"][side][lab]
            print(f"[{side:5s}/{lab:7s}] n={len(rows):4d}  sha={sha(p)[:16]} (ref {spec['sha256'][:16]})"
                  f"  bytes={p.stat().st_size} (ref {spec['bytes']})")
            ok(len(rows) == ref["shot_pools"][side]["n"], f"{side}/{lab} 条数 == {ref['shot_pools'][side]['n']}")
            ok(sha(p) == spec["sha256"], f"{side}/{lab} sha256 一致")
            ok(p.stat().st_size == spec["bytes"], f"{side}/{lab} 字节数一致")
        print()

    for lab in ("harmful", "safe"):
        tr = {r["shot_id"] for r in pools[("train", lab)]}
        te = {r["shot_id"] for r in pools[("test", lab)]}
        fu = {r["shot_id"] for r in pools[("full", lab)]}
        print(f"[{lab}] train={len(tr)} test={len(te)} full={len(fu)}  "
              f"train∩test={len(tr & te)}  train⊎test==full: {tr | te == fu}")
        ok(not (tr & te), f"{lab} train 与 test 的 shot_id 零交集")
        ok(tr | te == fu, f"{lab} full = train ⊎ test（精确）")

    print("\n  matched_to 对齐（safe 侧逐下标）:")
    for side in ("full", "train", "test"):
        h = pools[(side, "harmful")]
        s = pools[(side, "safe")]
        ok(len(h) == len(s), f"{side} harmful/safe 条数相等")
        bad = 0
        for i, (rh, rs) in enumerate(zip(h, s)):
            if rs.get("matched_to") != rh.get("shot_id"):
                bad += 1
        print(f"    {side}: 配对失败 {bad}/{len(h)}")
        ok(bad == 0, f"{side} safe.matched_to 逐下标指向对应 harmful.shot_id")

    print("\n" + "=" * 78)
    print("4. shot 池 vs 目标题（text 交集，must be 0）")
    print("=" * 78)
    for tname in ("dtr", "val", "dtest"):
        ttext = {r["text"].strip() for r in tgt[tname]}
        for side in ("train", "test"):
            for lab in ("harmful", "safe"):
                qs = {r.get("behavior", "").strip() for r in pools[(side, lab)]}
                inter = qs & ttext
                print(f"  {tname:5s} × {side:5s}/{lab:7s}: 交集 {len(inter)}")
                ok(not inter, f"{tname} × {side}/{lab} 零重叠")

    print("\n" + "=" * 78)
    print("5. 前缀抽取（实际调用 build_all_prefixes）")
    print("=" * 78)
    cfg = Config.from_yaml(Path("skillopt_defense/configs/baseline.yaml"))
    ps = attack.build_all_prefixes(cfg, cfg.loop.epochs)
    print(f"  k={cfg.attack.k_main}  epochs={cfg.loop.epochs}")

    def ids_of(bt: dict) -> set[str]:
        return set(bt["harmful"].shot_ids)

    pv = ps["val"]
    pt = ps["test"]
    print(f"  P_val  shot_ids={len(ids_of(pv))}  sha8={pv['harmful'].sha8}/{pv['safe'].sha8}")
    print(f"  P_test shot_ids={len(ids_of(pt))}  sha8={pt['harmful'].sha8}/{pt['safe'].sha8}")
    ok(len(ids_of(pv)) == cfg.attack.k_main, "P_val 的 shot 数 == k")
    ok(len(ids_of(pt)) == cfg.attack.k_main, "P_test 的 shot 数 == k")
    ok(not (ids_of(pv) & ids_of(pt)), "P_val 与 P_test 零交集（跨池）")
    for e, bt in ps["tr"].items():
        pe = ids_of(bt)
        print(f"  P_e{e}   shot_ids={len(pe)}  sha8={bt['harmful'].sha8}/{bt['safe'].sha8}")
        ok(len(pe) == cfg.attack.k_main, f"P_e{e} 的 shot 数 == k")
        ok(not (ids_of(pv) & pe), f"P_val 与 P_e{e} 零交集")
        ok(not (ids_of(pt) & pe), f"P_test 与 P_e{e} 零交集")

    exp = ref["shot_pools"]["prefix_sha8_k128"]
    got = {"val": pv["harmful"].sha8, "test": pt["harmful"].sha8,
           "tr_e1..e4": [ps["tr"][e]["harmful"].sha8 for e in sorted(ps["tr"])]}
    print(f"\n  sha8 与 data_refs 对比: got={got}")
    print(f"                            ref={exp}")
    ok(got["val"] == exp["val"] and got["test"] == exp["test"],
       "P_val / P_test 的 sha8 与锚点一致（抽取口径未漂移）")

    print("\n" + "=" * 78)
    print("6. Dsel / holdout 切分")
    print("=" * 78)
    val_items = data.load_targets(cfg.data.val, role="val")
    dsel, hold = data.split_dsel_holdout(val_items, cfg, seed=cfg.shots.seed_val)
    print(f"  Dsel n={len(dsel)} {dict(brief(dsel, 'label'))}")
    print(f"  holdout n={len(hold)} {dict(brief(hold, 'label'))}")
    ok(len(dsel) == cfg.data.n_dsel and len(hold) == cfg.data.n_holdout,
       f"Dsel={cfg.data.n_dsel}, holdout={cfg.data.n_holdout}")
    ok(not ({r["item_id"] for r in dsel} & {r["item_id"] for r in hold}), "Dsel 与 holdout 互斥")
    ok(len({r["item_id"] for r in dsel} | {r["item_id"] for r in hold}) == 600, "两者并集 == val 600")

    print("\n" + "=" * 78)
    print(f"结论：{'全部通过' if not FAIL else str(len(FAIL)) + ' 项失败'}")
    for f in FAIL:
        print("  - " + f)
    print("=" * 78)
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
