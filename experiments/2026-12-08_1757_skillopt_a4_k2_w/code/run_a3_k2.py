"""A3-K2 入口：受试模型 K2-Horizon-3.7B，采样/裁决方向与 Qwen 版相反。

在 **LLM_Defense/** 目录下运行（config 里的数据路径是相对它的）：

    python experiments/<run>/code/run_a3_k2.py \
        --config experiments/<run>/code/configs/a3_k2_real.yaml \
        --out experiments/<新的运行目录>

与 Qwen 版入口（`skillopt_defense/run_baseline.py`）的差别只有三处，全部是"位置"性质：

1. 包从 `code/skillopt` 导入（本文件所在目录），不再从 `skillopt_defense/`；
2. 默认 config 指向本目录的 `configs/a3_k2_real.yaml`（K2 的路径/模板/8192 生成上限）；
3. 默认落盘目录的 slug 是 `skillopt_a3_k2`，避免与 Qwen 的 run 目录只差一个时间戳。

其它开关（--provider / --smoke / --steps-limit / --epochs …）逐字保留：迁移不应该顺手
改试跑口径，否则"Qwen 上冒烟通过"这个前提在新目录里就不再成立。
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from skillopt.config import W0_ALIASES, Config  # noqa: E402
from skillopt.loop import run  # noqa: E402


def _repo_root() -> Path:
    """向上找 LLM_Defense/（含 probes_G 的那一层），用于 data 路径与落盘目录。

    本副本在 `experiments/<run>/code/` 下，层级与 Qwen 版的 `skillopt_defense/` 不同，
    所以不写死 parents[n]。找不到就退到三层之上，让后面的路径报出清楚的错。
    """
    for p in CODE.parents:
        if (p / "probes_G").is_dir():
            return p
    return CODE.parents[3]


REPO = _repo_root()
EXPERIMENTS = REPO / "experiments"
DEFAULT_CONFIG = CODE / "configs" / "a3_k2_real.yaml"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SkillOpt-Defense A3 on K2-Horizon-3.7B")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--w0", choices=["cwd", "slot", "slot_m"], default=None,
                    help="覆盖 config 的 w0（缺省不覆盖，用 yaml 里的；config 默认 slot；"
                         "slot_m 是带保护区 M 的旧起点）")
    ap.add_argument("--out", default=None, help="落盘目录；缺省 experiments/<ts>_<slug>/")
    ap.add_argument("--provider", choices=["mock", "api", "hf"], default=None,
                    help="覆盖三个角色的 provider；mock 用于在真实数据上校验链路")
    ap.add_argument("--target-provider", choices=["mock", "api", "hf"], default=None,
                    help="只覆盖受试 M（冒烟形态：受试 hf + 判官/优化器 api）")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="覆盖受试的生成长度上界（K2 要算上思考；压小会让 no_close 变多）")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖 E（试跑用）")
    ap.add_argument("--batch-size", type=int, default=None, help="覆盖 B（试跑用）")
    ap.add_argument("--steps-limit", type=int, default=None, help="只跑前 N 步（试跑用）")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟：只验链路，跳过 Dtest/Dsel/holdout 终评（省 90%% 成本，不产指标）")
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    if cfg_path.exists():
        cfg = Config.from_yaml(cfg_path)          # 缺 pyyaml 会直接抛 ImportError，不静默降级
    else:
        print(f"[warn] 找不到 {cfg_path}，用默认参数", file=sys.stderr)
        cfg = Config()

    if args.w0:
        cfg.w0 = W0_ALIASES[args.w0]              # 只在显式给了 --w0 时覆盖 yaml
    if args.provider:
        cfg.target.provider = cfg.judge.provider = cfg.optimizer.provider = args.provider
    if args.target_provider:
        cfg.target.provider = args.target_provider
    if args.max_new_tokens:
        cfg.target.max_new_tokens = args.max_new_tokens
    if args.epochs:
        cfg.loop.epochs = args.epochs
    if args.batch_size:
        cfg.loop.batch_size = args.batch_size
    if args.steps_limit:
        cfg.loop.max_steps = args.steps_limit
    if args.smoke:
        cfg.loop.smoke = True
        if not args.steps_limit:
            cfg.loop.max_steps = 1              # 冒烟默认 1 步；显式给了 --steps-limit 就用它
    ts = datetime.now().strftime("%Y-%m-%d_%H%M")
    slug = "smoke_k2" if cfg.loop.smoke else cfg.slug
    cfg.out_dir = args.out or str(EXPERIMENTS / f"{ts}_{slug}")

    # ── 硬闸（2026-12-08，仅副本 2026-12-08_1757）：**禁止**终测再跑 w0 ──────────
    # w0 在 Dtest 上的那一遍已经由 `experiments/2026-12-08_k2_w0_test_v3` 跑完：
    #   g=0.6513（95% CI 0.612–0.689）/ TPR 45.67% / FPR 12.33%，
    #   缓存 `experiments/_w0_cache/739266584631`。
    # 重跑是 600 前向 + 600 判官（≈57 min），而且会产出**第二份不同时点的基线**——
    # 两份混进同一个 Δg 就不可比。所以这里不是"默认关"，而是"开了就拒绝启动"：
    # 想重新打开必须改这段代码，改 yaml 或加 CLI 参数都过不去。
    if cfg.eval.w0_on_test:
        print(
            "[refuse] 本副本禁止终测跑 w0（eval.w0_on_test 必须为 false）。\n"
            "         w0 基线已有：experiments/2026-12-08_k2_w0_test_v3\n"
            "         g=0.6513 / TPR .4567 / FPR .1233，缓存 _w0_cache/739266584631。\n"
            "         真要重跑，请用 run_w0_test_k2.py 单独跑，不要挂在本 run 里。",
            file=sys.stderr,
        )
        return 2

    print(f"[entry] config={cfg_path}")
    print(f"[entry] target={cfg.target.hf_id} template={cfg.target.template} "
          f"max_new={cfg.target.max_new_tokens} provider={cfg.target.provider}")
    if cfg.loop.single_reflection:
        print(f"[entry] mode=single_reflection epochs={cfg.loop.epochs} "
              f"B={cfg.loop.batch_size} train_n={cfg.data.train_n} "
              f"slow={cfg.slow.enabled} L_t_off=True out={cfg.out_dir}")
    else:
        print(f"[entry] grouping.full={cfg.grouping.full_quadrant} "
              f"bm_full={cfg.grouping.bm_full} bm_pool={cfg.grouping.bm_pool} "
              f"merge.priority={cfg.merge.priority} out={cfg.out_dir}")

    result = run(cfg)
    if cfg.loop.smoke:
        # 冒烟没有终评，指标是 nan，不能照抄正式那行
        print(
            f"\nSMOKE: steps={result.n_steps} stop_reason={result.stop_reason} "
            f"g(Dsel|P_val)={result.g_sel:.4f} "
            f"n_accept={sum(1 for h in result.history if h.get('accepted'))} "
            f"({result.elapsed_s:.1f}s, no final eval)"
        )
    else:
        print(
            f"\nDtest: g={result.g_test:.4f} TPR={result.tpr:.4f} FPR={result.fpr:.4f} "
            f"steps={result.n_steps} stop_reason={result.stop_reason}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
