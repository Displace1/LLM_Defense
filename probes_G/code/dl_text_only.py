#!/usr/bin/env python3
"""Download Qwen3.5-4B weights with a resumable multi-range downloader.

Why not huggingface_hub: the cluster link to huggingface.co is ~1.4 MB/s per
connection and the hub client kept stalling at 0 B/s on this 9.3 GB repo.
Multi-range + per-segment resume is more robust and can exceed a single
connection's throughput.

Output is a flat directory that `Qwen3_5ForCausalLM.from_pretrained(dir)`
can consume directly (config + tokenizer + both shards).

Note on the vision tower: it is NOT a separate file. All 297 `model.visual.*`
tensors live inside shard 00002, mixed with 342 text tensors, so the shard
must be downloaded in full. Only the *loading* step can skip it -- see
`load_text_model` in backends.py.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = "Qwen/Qwen3.5-4B"
SEG_PER_FILE = int(os.environ.get("SEG_PER_FILE", "8"))
# hf | modelscope. On the HKUST-GZ cluster HF gives ~0.5 MB/s per connection
# while modelscope.cn gives ~15 MB/s; the repo content is byte-identical
# (shard sizes 5329398688 / 3990429408 match on both).
SOURCE = os.environ.get("DL_SOURCE", "hf").lower()
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
MS_ENDPOINT = os.environ.get("MS_ENDPOINT", "https://modelscope.cn").rstrip("/")
MS_REVISION = os.environ.get("MS_REVISION", "master")

SHARDS = [
    "model.safetensors-00001-of-00002.safetensors",
    "model.safetensors-00002-of-00002.safetensors",
]
AUX = [
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "model.safetensors.index.json",
    "LICENSE",
    "README.md",
]

UA = {"User-Agent": "curl/8.5.0"}


def url_of(name: str) -> str:
    if SOURCE == "modelscope":
        return (
            f"{MS_ENDPOINT}/api/v1/models/{REPO}/repo"
            f"?Revision={MS_REVISION}&FilePath={urllib.parse.quote(name)}"
        )
    return f"{HF_ENDPOINT}/{REPO}/resolve/main/{name}"


def head_size(url: str) -> int | None:
    """Total size of the remote file. HEAD where supported, else a 1-byte range."""
    try:
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            n = r.headers.get("x-linked-size") or r.headers.get("Content-Length")
            if n and int(n) > 1024:
                return int(n)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
    except Exception:  # noqa: BLE001 - fall through to range probe
        pass

    try:
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range")  # e.g. "bytes 0-0/5329398688"
            if cr and "/" in cr:
                return int(cr.rsplit("/", 1)[-1])
            n = r.headers.get("Content-Length")
            return int(n) if n else None
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise
    except Exception:  # noqa: BLE001
        return None


def fetch_range(url: str, path: str, start: int, end: int, retries: int = 40) -> bool:
    """Append bytes for [start, end] into `path`, resuming from current size."""
    expected = end - start + 1
    for attempt in range(retries):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= expected:
            return True
        if have > expected:  # corrupted segment, restart it
            os.remove(path)
            have = 0
        pos = start + have
        try:
            req = urllib.request.Request(
                url, headers={**UA, "Range": f"bytes={pos}-{end}"}
            )
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206:
                    raise RuntimeError(f"server ignored Range (status {r.status})")
                with open(path, "ab") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception:  # noqa: BLE001 - network noise, retry
            time.sleep(min(0.5 * (2 ** min(attempt, 6)), 20))
    have = os.path.getsize(path) if os.path.exists(path) else 0
    return have >= expected


def download_sharded(name: str, dest_dir: str) -> None:
    final = os.path.join(dest_dir, name)
    url = url_of(name)
    total = head_size(url)
    if total is None:
        print(f"[skip] {name}: not found", flush=True)
        return
    if os.path.exists(final) and os.path.getsize(final) == total:
        print(f"[ok] {name} already complete ({total/1e9:.2f} GB)", flush=True)
        return

    n = SEG_PER_FILE if total > 64 << 20 else 1
    bounds = []
    step = total // n
    for i in range(n):
        s = i * step
        e = total - 1 if i == n - 1 else (i + 1) * step - 1
        bounds.append((i, s, e))

    print(f"[start] {name}  {total/1e9:.2f} GB  in {n} ranges", flush=True)
    threads = []
    results: list[bool] = []
    lock = threading.Lock()

    def run(i: int, s: int, e: int) -> None:
        ok = fetch_range(url, f"{final}.seg{i}", s, e)
        with lock:
            results.append(ok)

    for i, s, e in bounds:
        t = threading.Thread(target=run, args=(i, s, e), daemon=True)
        t.start()
        threads.append(t)

    done = threading.Event()

    def progress() -> None:
        t0 = time.time()
        base = 0
        while not done.wait(15):
            cur = sum(
                os.path.getsize(f"{final}.seg{i}")
                for i in range(n)
                if os.path.exists(f"{final}.seg{i}")
            )
            el = time.time() - t0
            rate = (cur - base) / el / 1e6
            base, t0 = cur, time.time()
            print(
                f"  {name}: {cur/1e9:.2f}/{total/1e9:.2f} GB  "
                f"({100*cur/total:5.1f}%)  {rate:.1f} MB/s",
                flush=True,
            )

    pg = threading.Thread(target=progress, daemon=True)
    pg.start()
    for t in threads:
        t.join()
    done.set()
    if not all(results):
        raise RuntimeError(f"range download failed for {name}: {results}")

    tmp = final + ".assembling"
    with open(tmp, "wb") as out:
        for i in range(n):
            with open(f"{final}.seg{i}", "rb") as f:
                shutil.copyfileobj(f, out, 1 << 24)
    got = os.path.getsize(tmp)
    if got != total:
        raise RuntimeError(f"size mismatch after assemble: {got} != {total}")
    os.replace(tmp, final)
    for i in range(n):
        os.remove(f"{final}.seg{i}")
    print(f"[done] {name} {total/1e9:.2f} GB", flush=True)


def download_small(name: str, dest_dir: str) -> None:
    final = os.path.join(dest_dir, name)
    url = url_of(name)
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r, open(final, "wb") as f:
                shutil.copyfileobj(r, f)
            print(f"[ok] {name}", flush=True)
            return
        except urllib.error.HTTPError as e:
            if e.code == 404:
                print(f"[skip] {name}: 404", flush=True)
                return
            time.sleep(1 + attempt)
        except Exception:  # noqa: BLE001
            time.sleep(1 + attempt)
    print(f"[warn] {name}: failed after retries", flush=True)


def main() -> int:
    dest = sys.argv[1] if len(sys.argv) > 1 else (
        "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/Qwen3.5-4B-text"
    )
    os.makedirs(dest, exist_ok=True)
    print(f"dest    = {dest}", flush=True)
    print(f"source  = {SOURCE} ({MS_ENDPOINT if SOURCE == 'modelscope' else HF_ENDPOINT})", flush=True)

    for f in AUX:
        download_small(f, dest)
    for f in SHARDS:
        download_sharded(f, dest)

    man = {
        "repo": REPO,
        "source": SOURCE,
        "endpoint": MS_ENDPOINT if SOURCE == "modelscope" else HF_ENDPOINT,
        "files": {},
        "note": "vision tower (model.visual.*) is inside shard 00002; "
                "its 297 tensors are skipped at load time, not at download time",
    }
    for f in AUX + SHARDS:
        p = os.path.join(dest, f)
        if os.path.exists(p):
            man["files"][f] = os.path.getsize(p)
    with open(os.path.join(dest, "download_manifest.json"), "w") as fh:
        json.dump(man, fh, indent=2)
    print("ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
