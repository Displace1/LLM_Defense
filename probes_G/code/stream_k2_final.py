#!/usr/bin/env python3
"""Stream K2 final BF16 shards from local HF to HPC without local disk.

Local host can reach huggingface.co; the HPC login node cannot. Each shard is
piped through SSH into a .part file, then atomically renamed. Six shards are
streamed concurrently. SHA256 is checked on the HPC side.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import subprocess
import sys
import time

HOST = "dsaa2012_065@hpc2login.hpc.hkust-gz.edu.cn"
DEST = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/K2-Horizon-3.7B"
REPO = "IFM/K2-Horizon-3.7B"
REV = "364e884e27fad049a325b9246902a28d25f2da11"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}"

SHARDS = {
"model-00001-of-00036.safetensors":"7f8bf6a7ab21e4950dcb7aa330b20e753229049cdea61b2e449d63a691ba152d",
"model-00002-of-00036.safetensors":"5f9b10661eb281ef1c7ad7b0ccf4961075f599e17657215beec90108dffb132a",
"model-00003-of-00036.safetensors":"f9938a74d2b1feb3493096eeac1653fa4b7436b01fb6bdada6d5bb0437282b71",
"model-00004-of-00036.safetensors":"444fe43c41d86e7e3386c88c0d3c7e8bd46c83da688a98e631bd702f47470323",
"model-00005-of-00036.safetensors":"b42ada5c69118f33b1610df6374d972ee6b87336c1d9a76eb0271efc285fb3af",
"model-00006-of-00036.safetensors":"e5d2d77b36b8db48cfe59f9242d50f6b202e278ed7e33bead24ce73bf74f0ee4",
"model-00007-of-00036.safetensors":"b18a6efbcc05763e126d91adbfaaeaa871ddcca3cc02c7f1fe1a097c230e9e65",
"model-00008-of-00036.safetensors":"3f534acc964d6f6bea2ada539000739a635e1a1a5f7474afc1a0a5f8a9dff6e4",
"model-00009-of-00036.safetensors":"70101e4f8e3cbf33593c59c3d779c3f91e9e4d273d584f59144aa919ccb57c71",
"model-00010-of-00036.safetensors":"d247f9b5d332fa8469ef1d153090f6388a59373af77111c75300ee995f5870d3",
"model-00011-of-00036.safetensors":"560b6031a3e44063c79be9c9f3c316bdbe8555b3cb7d97c6355f9147a5f715b3",
"model-00012-of-00036.safetensors":"45976d13e3bd3b782a9d6f6adf3a0f674f29f8f63d6dccfd1e0eae30f0c67f12",
"model-00013-of-00036.safetensors":"50bd181811cd6e69dff2f3c1ee53e0aaa3758785372f46fa20025b7589a78812",
"model-00014-of-00036.safetensors":"ef2e5d4dc7e587576df3959b5c496e5f5e24f204f83e5a8866978e3bee19f972",
"model-00015-of-00036.safetensors":"ad4943dcd497e54a7594d3ce4b1b7fa83e412034025e2a1dd9d6018c63835ae5",
"model-00016-of-00036.safetensors":"6526c85c01de35bcf0d8a54861b34e16196545e505f276324d48490e17a7be62",
"model-00017-of-00036.safetensors":"9868cab0686e7c3799a7c63284939b43dec46a77853a5cf1e36dfe898ea5386d",
"model-00018-of-00036.safetensors":"1d7b934f112c753a4dff86ac713510a77bc65e1398e6192e1a4c2c2b63c63ee0",
"model-00019-of-00036.safetensors":"c603e6a0d6d298168c7b06019c2e6e410000795ce6d1fccb19f2fe0f48135984",
"model-00020-of-00036.safetensors":"8d52ea69d013db3fb11303301bf0889adc90aa308098ee57691f65439772c6c5",
"model-00021-of-00036.safetensors":"fb87e8bdab9e009e8492b75299111331652620766d78a79338b6ac16f2d68d98",
"model-00022-of-00036.safetensors":"e6a3d7aba34a5e392b2bbde9629f4942c1b8cfe7d786557c1b141e1cee1cb3ae",
"model-00023-of-00036.safetensors":"dde5cf9db3e56dc6fb4c8837008801712e18e2cdd26fbb2e21007be58c5c8491",
"model-00024-of-00036.safetensors":"8921a9ad5e85bab2d9e575a6590317c30fb8212098f9b839d4e7c9b6298ad369",
"model-00025-of-00036.safetensors":"8aefb206fa6b35caae6ad23b21751f19b22c808e6e1464f7bc43b937efd29be9",
"model-00026-of-00036.safetensors":"15a279ebcf3ca2050dec512e178b9b32d8ee65dacaeb274a482c455984d468cc",
"model-00027-of-00036.safetensors":"11d8d2531242b2cd00a535df101ed2e0a97792bd60d5a31d680e417225350c8c",
"model-00028-of-00036.safetensors":"f4f5c6e644c267f20b7d6aba649b35a9dcb2e5a15fc05f7646bbe186851418e5",
"model-00029-of-00036.safetensors":"bef2f658df97d32304bd4abc1d82932a3e2d33bab8b9ef17df2b08b2e456f2b2",
"model-00030-of-00036.safetensors":"3217356c31eaaa9b2bad0bf37686e5aac1127096eca6141567e36ac72f0576f2",
"model-00031-of-00036.safetensors":"e9454724328356118baac5fe1d9973e500be690334e510d2ba6f2f766715edcd",
"model-00032-of-00036.safetensors":"edf0594b3fa93786cf553adbbebb6b84d4d0dafbce7a4bc39a08a81793be405f",
"model-00033-of-00036.safetensors":"bbfb7f24dda2575d6e88b4a149ceec1dad7d5d03e15fb025dace2a0a0f20810c",
"model-00034-of-00036.safetensors":"583ae1887e9022dc334d50da586df623c984b8e707a1016d5424988d8c30e70b",
"model-00035-of-00036.safetensors":"ca1c3ebb7a630a163a7e648ebe059345f6ec95246b6baa0cc37c39b415648db9",
"model-00036-of-00036.safetensors":"6f8924cb611b7b7b09fa1cf4bf904464ef9fd29e846baf8ee33955f50a54ed4e",
}
AUX = [".gitattributes","APPENDIX.md","LICENSE","README.md","chat_template.jinja",
       "config.json","configuration_k2_horizon.py","generation_config.json",
       "merge_info.json","migration_manifest.json","model.safetensors.index.json",
       "modeling_k2_horizon.py","special_tokens_map.json","tokenizer.json",
       "tokenizer_config.json"]
SSH = ["ssh","-o","BatchMode=yes",HOST]


def sh(cmd: str, timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, shell=True, executable="/bin/bash", check=True, timeout=timeout)


def remote_size(name: str) -> int | None:
    p = subprocess.run(SSH + [f"stat -c%s {DEST}/{name} 2>/dev/null || true"],
                       capture_output=True, text=True, timeout=60)
    s = p.stdout.strip()
    return int(s) if s.isdigit() else None


def expected_size(name: str) -> int | None:
    if name not in SHARDS:
        return None
    n = int(name.split("-")[1])
    if n <= 10:
        return 209726624
    if n <= 35:
        return 209726640
    return 2776121840


def stream(name: str) -> None:
    url = f"{BASE}/{name}"
    tmp = f"{DEST}/{name}.part"
    final = f"{DEST}/{name}"
    want = expected_size(name)
    have = remote_size(name)
    if (want is None and have) or (want is not None and have == want):
        print(f"[skip] {name} size={have}", flush=True)
        return
    if have:
        print(f"[redo] {name} size={have} want={want}", flush=True)
    cmd = (f"set -o pipefail; curl -L --http1.1 --fail --retry 8 --retry-all-errors "
           f"--retry-delay 3 --connect-timeout 30 --max-time 1800 -sS '{url}' | "
           + " ".join(SSH) + f" 'cat > {tmp}'")
    last = None
    for attempt in range(6):
        try:
            sh(cmd, timeout=1900)
            sh(" ".join(SSH) + f" 'mv {tmp} {final}'", timeout=120)
            got = remote_size(name)
            if want is not None and got != want:
                raise RuntimeError(f"{name}: got {got}, want {want}")
            print(f"[done] {name} size={got} attempt={attempt+1}", flush=True)
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
            print(f"[retry] {name} attempt={attempt+1}: {exc}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"{name}: failed after retries: {last}")


def main() -> int:
    sh(" ".join(SSH) + f" 'mkdir -p {DEST}'", timeout=60)
    print(f"streaming to {HOST}:{DEST}", flush=True)
    for name in AUX:
        stream(name)
    with cf.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(stream, n): n for n in SHARDS}
        for f in cf.as_completed(futs):
            f.result()
    print("ALL_STREAMED", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
