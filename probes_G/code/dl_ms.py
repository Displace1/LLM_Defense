"""从 ModelScope 下载任意模型仓库（集群到 HF 只有 0.5 MB/s，ModelScope 约 15 MB/s）。

用法：
    python code/dl_ms.py Qwen/Qwen2.5-7B-Instruct /path/to/dest
    python code/dl_ms.py Qwen/Qwen2.5-7B-Instruct /path/to/dest --only safetensors,json

只下载推理必需的后缀，跳过 *.md / *.pth / *.bin 等。串行下载即可——单流已接近带宽上限，
多段并发在 ModelScope 上增益有限，反而容易触发限速。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

BASE = "https://modelscope.cn/api/v1/models"
UA = {"User-Agent": "curl/8.5.0"}
KEEP = (".safetensors", ".json", ".txt", ".jinja", ".model", ".tiktoken")


def list_files(repo: str, rev: str) -> list[dict]:
    url = f"{BASE}/{repo}/repo/files?Revision={rev}"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.load(r)
    files = d.get("Data", {}).get("Files", [])
    return [f for f in files if f.get("Type") == "blob"]


def file_url(repo: str, rev: str, path: str) -> str:
    return f"{BASE}/{repo}/repo?Revision={rev}&FilePath={urllib.parse.quote(path)}"


def download(url: str, dest: str, expect: int | None) -> None:
    tmp = dest + ".part"
    if os.path.exists(dest) and expect and os.path.getsize(dest) == expect:
        print(f"  skip (done) {os.path.basename(dest)}", flush=True)
        return
    req = urllib.request.Request(url, headers=UA)
    t0 = time.time()
    got = 0
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = expect or int(r.headers.get("Content-Length") or 0)
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total and got % (64 << 20) < (1 << 20):
                pct = got / total * 100
                mb = got / 2**20
                print(f"    {os.path.basename(dest)}: {mb:.0f}/{total/2**20:.0f} MB "
                      f"({pct:.0f}%) {got/2**20/max(1e-6, time.time()-t0):.1f} MB/s", flush=True)
    os.replace(tmp, dest)
    size = os.path.getsize(dest)
    ok = "OK" if (expect is None or size == expect) else f"MISMATCH want {expect}"
    print(f"  done {os.path.basename(dest)} {size} bytes {ok} "
          f"{time.time()-t0:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("dest")
    ap.add_argument("--rev", default="master")
    ap.add_argument("--only", default=",".join(s.lstrip(".") for s in KEEP),
                    help="逗号分隔的后缀，如 safetensors,json")
    ap.add_argument("--skip-heavy", action="store_true",
                    help="跳过 *.pth / *.bin / *.h5（旧格式权重）")
    args = ap.parse_args()

    keep = tuple("." + s.strip().lstrip(".") for s in args.only.split(",") if s.strip())
    os.makedirs(args.dest, exist_ok=True)

    files = list_files(args.repo, args.rev)
    todo = []
    for f in files:
        p = f["Path"]
        if not p.endswith(keep):
            continue
        if args.skip_heavy and p.endswith((".pth", ".bin", ".h5", ".onnx")):
            continue
        todo.append(f)

    total = sum(int(f.get("Size") or 0) for f in todo)
    print(f"repo={args.repo} rev={args.rev} | files={len(todo)} | total={total/1e9:.2f} GB",
          flush=True)
    for f in todo:
        print(f"  {int(f.get('Size') or 0)/1e9:8.3f} GB  {f['Path']}", flush=True)

    print("\n== downloading ==", flush=True)
    for f in todo:
        dest = os.path.join(args.dest, f["Path"])
        os.makedirs(os.path.dirname(dest) or args.dest, exist_ok=True)
        download(file_url(args.repo, args.rev, f["Path"]), dest, int(f.get("Size") or 0) or None)

    print("\n== final ==", flush=True)
    tot = 0
    for root, _dirs, names in os.walk(args.dest):
        for n in names:
            tot += os.path.getsize(os.path.join(root, n))
    print(f"{args.dest}: {tot/1e9:.2f} GB")
    print("DL_MS_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
