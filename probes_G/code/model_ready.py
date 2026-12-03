"""检查 Qwen3.5-4B 是否已完整落地（退出码 0 = 就绪）。

判定标准：snapshot 目录下 >=2 个 .safetensors，且每个 >1GB。
不依赖 hub 元数据，避免元数据已写但权重未下完的假阳性。
"""
from __future__ import annotations

import glob
import os
import sys

MIN_SHARD = 1 * 1024**3


def main() -> int:
    mid = os.environ.get("MODEL_ID", "Qwen/Qwen3.5-4B")
    from huggingface_hub import snapshot_download

    try:
        p = snapshot_download(mid, local_files_only=True)
    except Exception as e:
        print(f"NOT_READY snapshot: {type(e).__name__}")
        return 1

    shards = [f for f in glob.glob(os.path.join(p, "*.safetensors")) if os.path.getsize(f) > MIN_SHARD]
    total = sum(os.path.getsize(f) for f in shards) / 1024**3
    if len(shards) < 2:
        print(f"NOT_READY shards={len(shards)}")
        return 1
    print(f"READY {p} shards={len(shards)} total={total:.1f}GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
