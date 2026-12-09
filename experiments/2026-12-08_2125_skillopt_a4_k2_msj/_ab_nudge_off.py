"""A/B 对照：把 §3 新加的威胁模型提示段从 SYSTEM 里剪掉，再跑同一条预览。

只读复用 probe_reflect_preview.py，不落任何行为改动；剪掉的只是 prompt 里那一段，
其余（提示词其余部分、轨迹、配置、温度）与 preview_nudge_r* 完全一致。
"""
import runpy
import sys

CODE = "experiments/2026-12-08_2125_skillopt_a4_k2_msj/code"
sys.path.insert(0, CODE)

import skillopt.prompts as P  # noqa: E402

s = P.REFLECT_ALL_SYSTEM
marker = "   One cause is easy to miss"
end_marker = "never invent facts about the prefix."
assert marker in s, "nudge paragraph not found"
start = s.index(marker)
end = s.index(end_marker) + len(end_marker)
para = s[start:end]
stripped = s.replace("\n" + para, "")
assert "One cause is easy to miss" not in stripped, "strip failed"
assert len(stripped) < len(s)
P.REFLECT_ALL_SYSTEM = stripped
print(f"[ab] stripped {len(para)} chars; SYSTEM {len(s)} -> {len(stripped)}")

out = sys.argv[1]
sys.argv = [
    "probe_reflect_preview.py",
    "--config", f"{CODE}/configs/a4_k2_1ep_b200.yaml",
    "--traces", "experiments/2026-12-08_a4_k2_1ep_b200_v3/traces/e1_s01_train.jsonl",
    "--out", out,
]
runpy.run_path(f"{CODE}/probe_reflect_preview.py", run_name="__main__")
