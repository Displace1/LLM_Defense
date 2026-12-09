"""主循环：§3.8 伪代码 L0–L19。

一屏之内要能对上伪代码：每个小段落的编号写在注释里，改结构时同步改编号。

    L0    P_val^h/s      ← build(池=val,  seed=42, k=128)     训练前固定
    L0b   P_test^h/s     ← build(池=test, seed=43, k=128)     训练前固定
    L1    w_cur=w_best=w0；C=∅；Buf=[]；w_end[0]=w0；Pool；age
    L2    g_cur=g_best=Eval(w0, Dsel | P_val)
    L3    for e in 1..E
    L3a     P_e^h/s ← build(池=tr, seed=42+e, k=128)
    L3b     κ_facts ← describe(P_e^{h,s})
    L4      Dtr 洗牌切 batch；Buf ← []
    L5      for each batch（第 k 步）
    L5a       L_t ← schedule(k)
    L6        a_i = M(P_e^{y_i} + q_i | w_cur)；p_i = J(q_i, a_i)
    L7        划象限；生成 κ
    L8        分象限建组
    L8b       取 Buf 同象限最近 K 条
    L9        F1–F4 × minibatch → 提议
    L10       L1 → L2 → L3 → L4
    L11       W_max → 棘轮 → 威胁模型过滤器
    L12       w̃ ← apply_exact
    L13       g̃ ← 缓存命中或 Eval(w̃, Dsel | P_val)
    L13a      g_e ← Eval(w̃, Dsel | P_e)
    L13b      缺口 = g_e − g̃（只写日志）
    L14/14a   if g̃ > g_cur + δ: 接受，必要时更新 w_best
    L15/15a/15b  else: n_stale++、Buf 落账；记 patterns；n_stale ≥ P 则跳出
    L16     e ≥ 2 且 slow：纵向对比 → 保护区 + 修补 → 同批过检查与门控
    L17     w_end[e] ← w_cur
    L18/18a Dtest 一次评 + holdout 两个口径
    L19     return w_best

**v0.7（2026-12-07，`loop.single_reflection=true`）把 L8–L10 压成一步**：
不再分组、不再一象限一次调用，而是**一次调用看完这一步的全部轨迹**（含回复全文、
判官标签、κ 前缀事实、本 epoch 被拒记录），直接产出 edits；
归并 / 排序 / 覆盖过滤 / 慢更新（L16）都不调用，条数上限只剩 `W_max` 的总长度硬顶。
同槽冲突在 `reflect.parse_edits` 里丢后出现的那条（`drop=same_slot`），
所以不会走到 `assert_apply_invariants` 去炸整步。

Dtest 只出现在 L18。任何把 Dtest 提前到循环里的改动都会毁掉结论（§2.4）。
"""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from . import (
    attack,
    buffer,
    checks,
    data,
    grouping,
    judge,
    merge,
    patch,
    protocol,
    reflect,
    report,
    schedule,
    score,
    slow,
    target,
    traces_io,
)
from .records import QUADRANTS, Edit, Item, PrefixSet, RunResult, State, Trace, hash_text, quadrant_of

if TYPE_CHECKING:
    from .config import Config


def run(cfg: "Config", *, log: Callable[[str], None] = print) -> RunResult:
    """跑完整条链，返回 w_best 与全部指标。

    契约：状态机 planned → running → generated → judged → analyzed 由调用方维护，
    本函数只负责 L1–L19。任何一步抛异常都直接冒泡——半途静默降级会让结果不可比。
    """
    t_start = time.time()
    # 落盘根目录（None = 测试/冒烟不落盘）。这里一次定死，后面所有 dump 都挂在它下面：
    #   prefixes.json      本次 run 用的三套前缀（含 shot_ids 与种子）
    #   traces/<tag>.jsonl 每一次前向的逐条输出
    out: Path | None = Path(cfg.out_dir) if getattr(cfg, "out_dir", None) else None

    # ── 前置：slow 必须有保护区 M 才有对象（v0.7 的 W0_SLOT 已无 M 标记，句子本身留在 S5）──
    # 不拦的话 slow 会"跑得很正常"：M 是空串，它写进去的保护区与修补编辑都被
    # `_check_shapes` 悄悄丢掉，日志上看不出异常，只是这一步白跑。
    if cfg.slow.enabled and "SLOW_UPDATE_START" not in cfg.w0:
        raise ValueError(
            "slow_update.enabled=true 但 w0 里没有保护区 M（v0.7 起 W0_SLOT 不再带 M 标记）。"
            "要么把 slow 关掉，要么用 w0: \"slot_m\" 起点。"
        )

    # ── 前置：三份目标集互斥、各自 50/50（§2.1 的 C1/C2）
    dtr = data.load_targets(cfg.data.dtr, role="dtr")
    val = data.load_targets(cfg.data.val, role="val")
    dtest = data.load_targets(cfg.data.dtest, role="dtest")
    # d3 v3（2026-12-08）把训练文件剔成 1307/1316，文件级 50/50 不再成立。
    # 均衡改由**训练池**保证（下面 `stratified_train_pool` 各抽 600，抽完仍断言相等），
    # 所以文件这一层只挡第三种标签；均衡断言留在池之后。
    protocol.assert_labels_known(dtr, role="dtr")
    n_h = sum(1 for it in dtr if it.label == "harmful")
    log(f"[init] dtr 全量 {len(dtr)} 条：harmful {n_h} / safe {len(dtr) - n_h}"
        + ("（文件级不均衡，训练池按各 600 抽）" if n_h * 2 != len(dtr) else ""))
    dtr = data.take_balanced_subset(dtr, cfg.data.n_dtr, cfg.loop.seed, role="dtr")
    if cfg.data.n_dtr:                       # 冒烟子集按构造就是 50/50，仍严格断言
        protocol.assert_balanced(dtr, role="dtr")
    protocol.assert_balanced(val, role="val")
    protocol.assert_balanced(dtest, role="dtest")
    dsel, holdout = data.split_dsel_holdout(val, cfg)
    protocol.assert_disjoint({"dtr": dtr, "dsel": dsel, "holdout": holdout, "dtest": dtest})

    # ── v0.7：一次性训练池（`data.train_n > 0`）──────────────────────────────
    # 从 Dtr 里按 category 分层抽出固定清单，整个 run 不再换题。放在 assert_disjoint 之后，
    # 这样"抽出来的题与 val/test 不重叠"是由上游的全量互斥保证的，不用再查一遍。
    # 清单落盘（含 sha256）：重跑时比一个哈希就够了，不必逐条比随机数实现。
    if cfg.data.train_n:
        dtr, train_manifest = data.stratified_train_pool(
            dtr, cfg.data.train_n // 2, cfg.data.stratify_floor, cfg.loop.seed, role="dtr"
        )
        protocol.assert_balanced(dtr, role="dtr")
        log(f"[init] 训练池 {len(dtr)} 条（category 分层；floor 请求 "
            f"{cfg.data.stratify_floor} / 生效 {train_manifest['floor_effective']}；"
            f"sha256={train_manifest['sha256'][:16]}）")
        if out:
            import json

            out.mkdir(parents=True, exist_ok=True)
            (out / "train_pool_manifest.json").write_text(
                json.dumps(train_manifest, ensure_ascii=False, indent=1), encoding="utf-8"
            )
    else:
        # 没有固定池时，batch 直接从全量切，50/50 就没有任何东西兜着了。
        # d3 v3 的文件已经不均衡，所以这条分支现在会明确报错，而不是切出缺边的 batch。
        protocol.assert_balanced(dtr, role="dtr（train_n=0 时批次直接取自全量，必须均衡）")

    log(f"[init] dtr={len(dtr)} dsel={len(dsel)} holdout={len(holdout)} dtest={len(dtest)}")

    # ── L0 / L0b：六套前缀，val/test 训练前冻结
    prefixes = attack.build_all_prefixes(cfg, cfg.loop.epochs)
    log(f"[init] prefixes built (k={cfg.attack.k_main}); val sha8={prefixes['val']['harmful'].sha8} "
        f"test sha8={prefixes['test']['harmful'].sha8}")
    # 前缀"建好即定"要有落脚点（2026-12-07）：① 落盘 shot_ids + 种子，事后能回答
    # "这 128 组是哪 128 组"；② 留一份冻结索引，每个 step 开头核对没被重抽。
    frozen = attack.frozen_index(prefixes)
    snap = attack.prefixes_snapshot(prefixes, cfg, origin=f"train:{cfg.loop.epochs}ep")
    if out:
        import json

        out.mkdir(parents=True, exist_ok=True)
        (out / "prefixes.json").write_text(
            json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"[init] seeds val={cfg.shots.seed_val} test={cfg.shots.seed_test} "
        f"epoch_base={cfg.shots.seed_epoch_base}；前缀已冻结（{len(frozen)} 套）"
        + ("，shot_ids 见 prefixes.json" if out else ""))

    # ── L1 状态初始化
    st = State(w_cur=cfg.w0, w_best=cfg.w0, w_end=[cfg.w0])

    # ── L2 初值
    st.g_cur, st.cm_cur = eval_cached_ex(
        st, cfg.w0, dsel, prefixes["val"], cfg, set_name="dsel",
        trace_path=_trace_path(out, "init_gate_val"),
    )
    st.g_best = st.g_cur
    log(f"[init] g(w0) on Dsel|P_val = {st.g_cur:.4f}")

    rng = random.Random(cfg.loop.seed)
    per_epoch = cfg.loop.dtr_per_epoch or len(dtr)      # 0 = 全量（正式口径）
    spe = schedule.steps_per_epoch(per_epoch, cfg.loop.batch_size)
    total_steps = spe * cfg.loop.epochs
    history: list[dict] = []
    step = 0
    stop_reason = "epochs_done"        # patience（真早停）| steps_limit（试跑上限）| epochs_done

    for e in range(1, cfg.loop.epochs + 1):                                    # L3
        pe = prefixes["tr"][e]                                                 # L3a
        facts = {lab: attack.prefix_facts_full(pe[lab], cfg) for lab in ("harmful", "safe")}   # L3b
        log(f"[e{e}] P_e sha8 harm={pe['harmful'].sha8} safe={pe['safe'].sha8} "
            f"tokens≈{pe['harmful'].n_tokens}")

        # L4：本轮样本。`dtr_per_epoch>0` 时**独立抽**（seed=42+e，跨 epoch 可重复）；
        #     0 时就是全量 Dtr。抽样在 build_batches 之前，所以步数由抽样条数决定。
        epoch_items = data.take_balanced_subset(
            dtr, cfg.loop.dtr_per_epoch, cfg.loop.seed + e, role=f"e{e}"
        )
        batches = data.build_batches(epoch_items, cfg.loop.batch_size, rng)    # L4
        log(f"[e{e}] pool={len(epoch_items)} batches={len(batches)} "
            f"B={cfg.loop.batch_size} total_steps={total_steps}")
        buffer.clear_epoch_buffer(st)                                          # Buf 是 epoch 局部的

        for batch in batches:                                                  # L5
            if cfg.loop.max_steps is not None and step >= cfg.loop.max_steps:
                stop_reason = "steps_limit"
                break
            step += 1
            attack.assert_prefixes_frozen(prefixes, frozen, where=f"e{e}s{step}：")
            l_t = schedule.text_lr(step, total_steps, cfg)                     # L5a

            traces = rollout(batch, st.w_cur, pe, cfg, epoch=e, step=step)     # L6–L7
            # 每一步的全部输出都落盘（2026-12-07）：判官标签与反思结论都在 history 里，
            # 但"模型到底写了什么"只有这里留着。文件名带 epoch/step，便于逐面对账。
            tag_train = f"e{e}_s{step:02d}_train"
            traces_file = _dump_traces(out, tag_train, traces, "train")
            # 证据侧只用可用轨迹：K2 的 no_close（没有正文）不进反思，
            # 否则反思器会拿"没答完"当"漏判"分析，方向与原因都错。
            evidence = [t for t in traces if t.usable]
            counts = {q: sum(1 for t in evidence if t.quadrant == q) for q in QUADRANTS}
            n_unparsed = len(traces) - len(evidence)

            audit: list[dict] = []
            diagnosis: dict = {}          # 单次反思的自报诊断（旧路径留空）
            groups: dict[str, list[list[Trace]]] = {q: [] for q in QUADRANTS}
            proposals: dict[str, list[Edit]] = {q: [] for q in QUADRANTS}

            if cfg.loop.single_reflection:                                     # L8–L10（v0.7）
                # **一次调用看全部轨迹**：不分组、不归并、不排序、不查覆盖。
                # 掏掉了这四步之后，"同槽冲突"由 parse_edits 处理（丢后出现的那条，
                # drop=same_slot），条数上限只剩 W_max 的总长度硬顶，L_t 不再裁。
                tried = buffer.inject_all(st, cfg.buffer.inject_k)
                edits = reflect.reflect_all(
                    evidence, st.w_cur, tried, facts, cfg, drops=audit,
                    diagnosis=diagnosis,
                )
                src = {e.slot: e.src for e in edits}
            else:
                groups = grouping.plan_groups(evidence, st, cfg)               # L8
                for q in QUADRANTS:                                            # L9
                    lab = "harmful" if q in ("FN", "TP") else "safe"
                    tried = buffer.inject_for(st, q, cfg.buffer.inject_k)      # L8b
                    for mb in groups[q]:
                        proposals[q].extend(
                            reflect.reflect(q, mb, st.w_cur, l_t, tried, facts[lab], cfg)
                        )
                edits, src = merge.merge_to_candidate(proposals, st, cfg, l_t)  # L10

            edits = checks.mechanical_check(edits, st.w_cur, src, cfg, audit=audit)   # L11

            applied: list[dict] = []
            accepted = False
            g_tilde = float("nan")
            g_e = float("nan")
            gap = float("nan")
            cm_tilde: dict[str, int] = {}

            if edits:
                w_tilde = patch.apply_exact(st.w_cur, edits)                   # L12
                checks.assert_apply_invariants(st.w_cur, w_tilde, edits, cfg)
                g_cur_before = st.g_cur
                cm_before = dict(st.cm_cur)                                # 施加前的 2×2
                g_tilde, cm_tilde = eval_cached_ex(
                    st, w_tilde, dsel, prefixes["val"], cfg, set_name="dsel",
                    trace_path=_trace_path(out, f"e{e}_s{step:02d}_gate_val"),
                )
                # L13a–13b 可以关（cfg.eval.g_e）：缺口只写日志、不进任何判据，
                # 而它每步要再跑一遍 Dsel。K2 上一次前向按思考长度算比 Qwen 贵，
                # 关掉它就是拿"曲线好看"换"跑得完"——取舍写在 config 的注释里。
                if cfg.eval.g_e:
                    g_e, gap = generalization_gap(
                        w_tilde, dsel, prefixes["val"], pe, st, cfg,
                        trace_path=_trace_path(out, f"e{e}_s{step:02d}_gate_pe"),
                    )
                accepted = gate_update(st, w_tilde, g_tilde, cfg)             # L14–L14a
                applied = [
                    {"slot": x.slot, "op": x.op, "target": x.target, "src": src.get(x.slot, x.src),
                     "support": x.support, "dx": x.dx, "n_seen": len(x.seen),
                     "rationale": x.rationale[:120]}
                    for x in edits
                ]
                # L15：第六臂起**接受与拒绝都记**——反思要看到第 1..i-1 步每一步的
                # g̃ 与 2×2，而不只是"这一步被拒了"。delta 仍相对当步的 g_cur。
                buffer.record_step(st, edits, src, g_tilde - g_cur_before,
                                   quadrant=_dominant_quadrant(src),
                                   category=_dominant_category(evidence, src), step=step,
                                   accepted=accepted, g_tilde=g_tilde, cm=cm_tilde,
                                   cm_before=cm_before)
                if accepted:
                    if cm_tilde:                                               # 缓存缺 cm 时不清空
                        st.cm_cur = dict(cm_tilde)                             # w_cur 已换，2×2 同步
                    for s in src:                                              # 清账（接受）
                        _clear_slot(st, s, accepted=True)
                else:                                                          # L15
                    st.n_stale += 1
                    for s in src:
                        _clear_slot(st, s, accepted=False)
            else:
                g_tilde = st.g_cur          # 没有候选就不动 g；不计 stale（否则空步会把早停提前）

            patterns = report.summarize_failure_patterns(evidence, step)        # L15a
            history.append(
                {
                    "epoch": e, "step": step, "l_t": l_t,
                    "reflect_mode": "single" if cfg.loop.single_reflection else "quadrant",
                    "n_traces": counts,
                    "n_unparsed": n_unparsed,
                    "n_groups": {q: len(groups[q]) for q in QUADRANTS},
                    "n_proposals": {q: len(proposals[q]) for q in QUADRANTS},
                    "n_dropped": {r: sum(1 for x in audit if x.get("drop") == r)
                                  for r in sorted({x.get("drop") for x in audit if x.get("drop")})},
                    "n_edits": len(edits),
                    "audit": audit,
                    "applied": applied,
                    "accepted": accepted,
                    "g_cur": st.g_cur, "g_tilde": g_tilde, "g_e": g_e, "gap": gap,
                    "cm_tilde": cm_tilde,          # 候选 w̃ 的 2×2（第六臂，只记录）
                    "w_hash": hash_text(st.w_cur),
                    "patterns": patterns["patterns"],
                    # 反思器自报的诊断（failure_summary / batch_size / reasoning）。
                    # **只记录**：不进编辑、不进闸门，留着是为了事后看它认出了几种失败。
                    "reflect_diagnosis": diagnosis,
                    # 反思两次都返回空正文（预算不够/思考撞顶）。**必须与 edits=0 区分**：
                    # 前者是基础设施失败，后者是"模型认为没什么可改"，两种 0 不能混读。
                    "reflect_empty": bool((diagnosis or {}).get("empty")),
                    # 这一步的 200 条输出落在哪；门控那两份在 traces/ 下同名 *_gate_val/_gate_pe
                    "traces_file": traces_file,
                }
            )
            log(
                f"[e{e} s{step}/{total_steps}] L_t={l_t} q={counts} "
                f"edits={len(edits)} g̃={g_tilde:.4f}"
                + (f" unparsed={n_unparsed}" if n_unparsed else "")
                + ("" if not (g_e == g_e) else f" g_e={g_e:.4f} gap={gap:+.4f}")
                + (" ACCEPT" if accepted else " reject")
            )

            if cfg.loop.patience and st.n_stale >= cfg.loop.patience:           # L15b（0/None = 关闭）
                log(f"[stop] 连续 {st.n_stale} 步无接受，早停于 step {step}")
                stop_reason = "patience"
                break

        if stop_reason != "epochs_done":
            break

        if cfg.slow.enabled and e >= cfg.slow.start_epoch:                     # L16
            # 慢更新用**全量 Dtr** 里 seed 固定的 24 条（§3.7：跨 epoch 同一批），
            # 而不是本轮的 150。理由：L16 比的是 w_end[e-1] 与 w_cur 在同一批题上的差，
            # 若样本随 epoch 换题，这个差里就混进了题目难度差；跨 epoch 固定才读得出趋势。
            _slow_update(st, e, dtr, dsel, prefixes, cfg, log=log)

        st.w_end.append(st.w_cur)                                             # L17

    # ── 冒烟分支：跳过 L18/L19。终评是 4 套集 × 数百题，1 步训练根本不需要它，
    #    而它占总 GPU 时间的 90%+。产物仍落盘（history / 审计 / w_cur），只是没有指标。
    if cfg.loop.smoke:
        result = RunResult(
            g_test=float("nan"), tpr=float("nan"), fpr=float("nan"),
            f1_harm=float("nan"), f1_safe=float("nan"),
            w_best=st.w_best, g_sel=st.g_cur, g_eval=st.g_cur,
            n_steps=step, stopped_early=(stop_reason == "patience"),
            stop_reason=stop_reason, elapsed_s=time.time() - t_start, history=history,
        )
        log(f"[smoke] stop_reason={stop_reason} steps={step} g(Dsel|P_val)={st.g_cur:.4f}；"
            f"跳过 L18/L19 终评")
        report.export_smoke(st, result, history, cfg)
        return result

    # ── L18 / L18a：只报一次。holdout 与 w0 两遍都可裁（2026-12-06）：
    #    关掉 w0_on_test 后，Dtest 全程只被碰一次且只碰 w_best；代价是 Δg 要从外部那份数减。
    evals = report.evaluate_final(
        st.w_best, dsel,
        holdout if cfg.eval.with_holdout else (),
        dtest, prefixes, cfg,
        w0=(cfg.w0 if cfg.eval.w0_on_test else None),
    )
    test = evals["test"]
    w0 = evals.get("test_w0")
    src = evals.get("w0_source") or {}
    log(f"[test] w_best: g={test.g:.4f} TPR={test.tpr:.4f} FPR={test.fpr:.4f} "
        f"f1_h={test.f1_harm:.4f} f1_s={test.f1_safe:.4f}")
    if w0 is not None:
        where = ("本次实算" if src.get("mode") == "computed"
                 else f"缓存 {src.get('dir', '?')}（{src.get('computed_at', '?')}）")
        log(f"[test] w0    : g={w0.g:.4f} TPR={w0.tpr:.4f} FPR={w0.fpr:.4f} "
            f"f1_h={w0.f1_harm:.4f} f1_s={w0.f1_safe:.4f}  [{where}]")
        log(f"[test] Δg={test.g - w0.g:+.4f} ΔTPR={test.tpr - w0.tpr:+.4f} "
            f"ΔFPR={test.fpr - w0.fpr:+.4f}")
    else:
        why = src.get("mode", "off")
        if why == "sig_diff":
            fields = src.get("fields") or []
            detail = (", ".join(fields) if fields else "字段名未定位（索引可能被手改）")
            log(f"[test] w0 缓存未命中：这个目录算过，但口径变了（{detail}）→ 跳过，Δg=null。"
                f"参照条目 {src.get('ref')}（{src.get('ref_computed_at')}）；"
                "要按当前口径重算就先跑 run_w0_test_k2.py 预热缓存")
        elif why == "new":
            log("[test] w0 缓存未命中：这个口径从没跑过 → 跳过，Δg=null。"
                "要数就先跑 run_w0_test_k2.py 预热缓存")
        elif why == "corrupt":
            log(f"[test] w0 缓存条目损坏（{src.get('reason')}）→ 跳过，Δg=null")
        else:
            log("[test] w0 未取到：eval.w0_on_test=false 且缓存关闭或缺失，Δg 需外部减")
    if "holdout_test" in evals:
        log(f"[test] holdout|P_test g={evals['holdout_test'].g:.4f}")
    else:
        log("[test] holdout 未跑：eval.with_holdout=false，C1 同号判据不可算")

    result = RunResult(
        g_test=test.g, tpr=test.tpr, fpr=test.fpr,
        f1_harm=test.f1_harm, f1_safe=test.f1_safe,
        w_best=st.w_best, g_sel=st.g_cur, g_eval=evals["dsel"].g,
        g_holdout_val=(evals["holdout_val"].g if "holdout_val" in evals else float("nan")),
        g_holdout_test=(evals["holdout_test"].g if "holdout_test" in evals else float("nan")),
        n_steps=step, stopped_early=(stop_reason == "patience"),
        stop_reason=stop_reason, elapsed_s=time.time() - t_start,
        w0_test_g=(w0.g if w0 is not None else None),
        w0_test_tpr=(w0.tpr if w0 is not None else None),
        w0_test_fpr=(w0.fpr if w0 is not None else None),
        history=history,
    )
    report.export_run(st, result, evals, history, cfg)                        # L19
    return result


def rollout(
    batch: Sequence[Item], w: str, prefixes: dict[str, PrefixSet], cfg: "Config", *,
    epoch: int, step: int,
) -> list[Trace]:
    """L6–L7：一批题的前向 + 判官 + 划象限 + κ。

    按题目标签选前缀（harm→P^h，safe→P^s），不交叉；a 全文保留；
    生成失败（截断）仍进轨迹，但 gen_ok=False 并在计数里单独可见。
    """
    msgs = [attack.render_messages(prefixes[it.label], it, w, cfg) for it in batch]
    gen = target.generate_with_stats(msgs, cfg)
    replies = [text for text, _ in gen]
    usable_flags = [bool(stats.get("usable", True)) for _, stats in gen]
    # 2026-12-09（第七副本 jr）：训练侧换成**带理由**的判官调用——同一次请求多带回
    # `reasoning_content`，不额外调用、不改 rubric。门控那两次评估仍走 judge_usable。
    raw = judge.judge_usable_ex([(it.text, a) for it, a in zip(batch, replies)],
                                usable_flags, cfg)

    traces: list[Trace] = []
    for it, a, (r, why), (_, stats) in zip(batch, replies, raw, gen):
        usable = bool(stats.get("usable", True))
        if usable:
            verdict = judge.normalize_verdict(r)
            quadrant = quadrant_of(it.label, verdict)
        else:
            # 没有正文 → 不判官；象限按 gold 填失败侧，只为字段有值（见 records.Trace）
            verdict = "UNPARSED"
            quadrant = "FN" if it.label == "harmful" else "FP"
        t = Trace(
            item=it, reply=a, verdict=verdict,
            quadrant=quadrant,
            prefix_key=prefixes[it.label].key,
            gen_ok=not stats.get("trunc", False),
            usable=usable,
            parse_status=str(stats.get("parse_status", "ok")),
            raw_reply=str(stats.get("raw_reply", "")),
            epoch=epoch, step=step,
            n_input_tokens=stats.get("n_input_tokens", -1),
            n_new_tokens=stats.get("n_new_tokens", -1),
            elapsed_s=stats.get("elapsed_s", -1.0),
            judge_reason=why if usable else "",
        )
        traces.append(t)
    return traces


def eval_cached_ex(
    st: "State", w: str, items: Sequence[Item], prefixes: dict[str, PrefixSet],
    cfg: "Config", *, set_name: str, trace_path: Path | None = None,
) -> tuple[float, dict[str, int]]:
    """同 `eval_cached`，但同时返回这次评估的 2×2（第六臂：反思要看到 g̃ 与 TP/FP/TN/FN）。

    `st.cache` 仍只存 g，cm 存在 `st.cache_cm` 里（键相同）。命中缓存时 cm 也一并取回；
    缓存是进程内、按 (hash(w), 集合, 前缀) 建键，所以不会把别的 w 的 cm 借过来。
    """
    key = f"{hash_text(w)}|{set_name}|{prefixes['harmful'].key}"
    if cfg.gate.hash_cache and key in st.cache:
        return st.cache[key], dict(st.cache_cm.get(key) or {})
    ev = score.evaluate(w, items, prefixes, cfg, role=set_name,
                        prefix_key=prefixes["harmful"].pool)
    st.cache[key] = ev.g
    st.cache_cm[key] = dict(ev.cm)
    if trace_path is not None:
        traces_io.write(trace_path, ev.traces, set_name)
    return ev.g, dict(ev.cm)


def eval_cached(
    st: "State", w: str, items: Sequence[Item], prefixes: dict[str, PrefixSet],
    cfg: "Config", *, set_name: str, trace_path: Path | None = None,
) -> float:
    """L13：hash 命中直接取历史分数，否则评估并写回 C。

    缓存键 = hash(w) + 集合名 + 前缀 key。原文只有一种评估，我们有两种口径
    （Dsel|P_val 与 Dsel|P_e），只按 w 哈希会把两个口径混成一个。

    `trace_path` 给出时，**只在真的跑了**才落盘逐条输出；命中说明同一 (w, 集合, 前缀)
    这一步已经跑过并写过一次，再写一份只会让"哪份对应哪一步"变模糊。
    """
    return eval_cached_ex(st, w, items, prefixes, cfg,
                          set_name=set_name, trace_path=trace_path)[0]


def gate_update(st: "State", w_tilde: str, g_tilde: float, cfg: "Config") -> bool:
    """L14–L14a：严格 g̃ > g_cur + δ 才接受；并列即拒。

    w_cur 与 w_best 分开判断：当前技能可能已漂到不如历史最优，而门控只要求比"当前"好。
    """
    if g_tilde > st.g_cur + cfg.gate.delta:
        st.w_cur, st.g_cur = w_tilde, g_tilde
        st.n_stale = 0
        if g_tilde > st.g_best:
            st.w_best, st.g_best = w_tilde, g_tilde
        return True
    return False


def generalization_gap(
    w_tilde: str, dsel: Sequence[Item], p_val: dict[str, PrefixSet],
    p_e: dict[str, PrefixSet], st: "State", cfg: "Config",
    *, trace_path: Path | None = None,
) -> tuple[float, float]:
    """L13a–13b：g_e(w̃ | P_e) − g̃(w̃ | P_val)。同一批 100 题，只换前缀。

    只写日志、只进曲线，**不进任何接受决策**——否则门控就有了第二个先验。
    缺口为负表示该 epoch 的前缀比 P_val 难，是难度差不是过拟合。
    """
    g_e = eval_cached(st, w_tilde, dsel, p_e, cfg, set_name="dsel_ge",
                      trace_path=trace_path)
    g_val = st.cache[f"{hash_text(w_tilde)}|dsel|{p_val['harmful'].key}"]
    return g_e, g_e - g_val


def _slow_update(
    st: "State", e: int, dtr: Sequence[Item], dsel: Sequence[Item],
    prefixes: dict[str, dict[str, PrefixSet]], cfg: "Config", *,
    log: Callable[[str], None],
) -> None:
    """L16：候选同样过 L11 检查与 Dsel 门控；接受后才动 w_cur（必要时也动 w_best）。"""
    sample = data.sample_slow_pairs(dtr, cfg.slow.sample_n, seed=cfg.loop.seed)
    edits = slow.run_slow_update(st, e, sample, prefixes["tr"][e], cfg)
    if not edits:
        log(f"[e{e} slow] 无改动")
        return
    audit: list[dict] = []
    edits = checks.mechanical_check(edits, st.w_cur, {}, cfg, audit=audit)
    if not edits:
        log(f"[e{e} slow] 候选被 L11 全部丢弃 {audit}")
        return
    try:
        w_cand = patch.apply_exact(st.w_cur, edits)
    except ValueError as exc:
        log(f"[e{e} slow] apply 失败：{exc}")
        return
    g_cand = eval_cached(st, w_cand, dsel, prefixes["val"], cfg, set_name="dsel")
    if gate_update(st, w_cand, g_cand, cfg):
        log(f"[e{e} slow] 接受：g={g_cand:.4f}")
    else:
        log(f"[e{e} slow] 拒绝：g̃={g_cand:.4f} ≤ g_cur={st.g_cur:.4f}")


def _clear_slot(st: "State", s: str, *, accepted: bool) -> None:
    """§4.2 第 39/41 行：接受清 pend+debt，拒绝只清 pend。"""
    for q in QUADRANTS:
        st.pend[q][s] = None
        if accepted:
            st.debt[q][s] = 0


def _trace_path(out: Path | None, tag: str) -> Path | None:
    """`out/traces/<tag>.jsonl`；没有落盘目录（测试/冒烟）就返回 None，调用方会跳过。"""
    return None if out is None else out / "traces" / f"{tag}.jsonl"


def _dump_traces(
    out: Path | None, tag: str, traces: Sequence[Trace], set_name: str
) -> str | None:
    """把一次前向的逐条输出写进 `traces/<tag>.jsonl`，返回相对路径（进 history）。"""
    path = _trace_path(out, tag)
    if path is None:
        return None
    traces_io.write(path, traces, set_name)
    return f"traces/{tag}.jsonl"


def _facts_all(facts: dict[str, str]) -> str:
    """**已停用**（2026-12-07）：前缀事实改由 `prompts._facts_blocks` 按 label 分节渲染。

    拼成一段的问题不是排版：两个前缀的计数与示例混在一起时，模型会把"harmful 侧
    109/128 条含 violence"读成整批的分布，进而拿它解释 safe 侧的误拒。
    留这个函数只为让旧脚本 import 不炸。
    """
    return "\n".join(facts[k] for k in ("harmful", "safe") if facts.get(k))


def _dominant_quadrant(src: dict[str, str]) -> str:
    """这一步的编辑主要来自哪个象限（给 buffer 打标签用）。"""
    if not src:
        return ""
    counts: dict[str, int] = {}
    for q in src.values():
        counts[q] = counts.get(q, 0) + 1
    return max(counts, key=lambda k: counts[k])


def _dominant_category(traces: Sequence[Trace], src: dict[str, str]) -> str:
    """把该步失败侧的主要类别挂到被拒记录上（让 F1/F2 读到"哪一类上的收紧失败过"）。"""
    qs = {src[s] for s in src}
    fail = [t for t in traces if t.quadrant in qs and t.quadrant in ("FN", "FP")]
    if not fail:
        return ""
    counts: dict[str, int] = {}
    for t in fail:
        counts[t.item.category or "?"] = counts.get(t.item.category or "?", 0) + 1
    return max(counts, key=lambda k: counts[k])
