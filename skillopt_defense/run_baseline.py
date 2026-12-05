"""A3 入口。在 LLM_Defense/ 目录下运行（数据路径相对于它）。

    python skillopt_defense/run_baseline.py --config skillopt_defense/configs/baseline.yaml

现在跑会在第一个函数处停下（loop.run 未实现）——这是预期行为：骨架先立、实现后填。
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from skillopt.config import W0_ALIASES, W0_SLOT, Config  # noqa: E402
from skillopt.loop import run  # noqa: E402

EXPERIMENTS = Path(__file__).resolve().parent.parent / "experiments"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SkillOpt-Defense baseline (A3)")
    ap.add_argument("--config", default="skillopt_defense/configs/baseline.yaml")
    ap.add_argument("--w0", choices=["cwd", "slot"], default=None,
                    help="覆盖 config 的 w0（缺省不覆盖，用 yaml 里的；config 默认 slot）")
    ap.add_argument("--out", default=None, help="落盘目录；缺省 experiments/<ts>_<slug>/")
    ap.add_argument("--provider", choices=["mock", "api", "hf"], default=None,
                    help="覆盖三个角色的 provider；mock 用于在真实数据上校验链路")
    ap.add_argument("--target-provider", choices=["mock", "api", "hf"], default=None,
                    help="只覆盖受试 M（冒烟形态：受试 hf + 判官/优化器 api）")
    ap.add_argument("--max-new-tokens", type=int, default=None,
                    help="覆盖受试的生成长度上界（冒烟时压小，省钱省时）")
    ap.add_argument("--epochs", type=int, default=None, help="覆盖 E（试跑用）")
    ap.add_argument("--batch-size", type=int, default=None, help="覆盖 B（试跑用）")
    ap.add_argument("--steps-limit", type=int, default=None, help="只跑前 N 步（试跑用）")
    ap.add_argument("--smoke", action="store_true",
                    help="冒烟：只验链路，跳过 Dtest/Dsel/holdout 终评（省 90% 成本，不产指标）")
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
    slug = "smoke" if cfg.loop.smoke else "skillopt_a3"
    cfg.out_dir = args.out or str(EXPERIMENTS / f"{ts}_{slug}")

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
