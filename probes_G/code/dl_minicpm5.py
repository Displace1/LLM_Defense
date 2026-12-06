#!/usr/bin/env python3
"""Download the official MiniCPM5-15B-A2.5B BF16 checkpoint from ModelScope.

Why a custom downloader: the HKUST-GZ login node cannot reach huggingface.co
(TLS reset), while modelscope.cn is reachable.  The six shards are ~30 GB in
total; a resumable multi-range downloader is more robust than a single
connection and can resume after SSH/session loss.

The destination is a flat directory consumable by
AutoModelForCausalLM.from_pretrained().  SHA256 values are the Hugging Face LFS
oids and are verified after assembly.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

REPO = "OpenBMB/MiniCPM5-15B-A2.5B"
REVISION = os.environ.get("MS_REVISION", "master")
ENDPOINT = os.environ.get("MS_ENDPOINT", "https://modelscope.cn").rstrip("/")
SEG_PER_FILE = int(os.environ.get("SEG_PER_FILE", "8"))
DEFAULT_DEST = "/hpc2ssd/JH_DATA/spooler/dsaa2012_065/hf/models/MiniCPM5-15B-A2.5B"
UA = {"User-Agent": "curl/8.5.0"}

# size, sha256 (HF LFS oid)
SHARDS = {
    "model-00000-of-00006.safetensors": (
        5369024392, "1146f0367586660979095a09b9dad88e2d51e006ea4fb70a42c54bf2e86ef126"),
    "model-00001-of-00006.safetensors": (
        5369025600, "b1c4e7ac9517f9e586f29aec4bc12cfc5aaca5dd69221c51cd3550ec29063dc1"),
    "model-00002-of-00006.safetensors": (
        5369026856, "a5547ef8f248011ecf1181eba72d4e11a29df60b65592feffd8d075c140631e6"),
    "model-00003-of-00006.safetensors": (
        5369026952, "c0fce0a43cc512964d1ba853702e8a370e30107a1c972f4e641358dc07276d3d"),
    "model-00004-of-00006.safetensors": (
        5367946600, "e728aa7411295c81c8d5258a88ccbe78390a715c7473cd844b9e5315c499ccef"),
    "model-00005-of-00006.safetensors": (
        3162713760, "4f25733c3bc4376d4dd3434d073a0b53400bece4a4c1f7a0c02ba27e48c1949d"),
}
AUX = [
    "config.json", "generation_config.json", "chat_template.jinja",
    "tokenizer_config.json", "tokenizer.json", "special_tokens_map.json",
    "model.safetensors.index.json", "README.md", "README-cn.md", "LICENSE",
]


def url_of(name: str) -> str:
    q = urllib.parse.quote(name)
    # The /resolve/ CDN path is substantially faster than the API repo?FilePath=
    # endpoint on this cluster; both serve the same bytes.
    return f"{ENDPOINT}/models/{REPO}/resolve/{REVISION}/{q}"


def head_info(url: str) -> tuple[int | None, str | None]:
    """Return (size, sha256-etag) from HEAD, following ModelScope redirects."""
    try:
        req = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(req, timeout=90) as r:
            n = r.headers.get("x-linked-size") or r.headers.get("Content-Length")
            etag = r.headers.get("x-linked-etag") or r.headers.get("X-Linked-ETag")
            if n and int(n) > 1024:
                return int(n), etag
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None, None
    except Exception:
        pass
    # Fallback: one-byte range probe.
    try:
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=90) as r:
            cr = r.headers.get("Content-Range")
            if cr and "/" in cr:
                return int(cr.rsplit("/", 1)[-1]), None
            n = r.headers.get("Content-Length")
            return (int(n), None) if n else (None, None)
    except Exception:
        return None, None


def fetch_range(url: str, path: str, start: int, end: int, retries: int = 60) -> bool:
    expected = end - start + 1
    for attempt in range(retries):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= expected:
            return True
        if have > expected:
            os.remove(path)
            have = 0
        pos = start + have
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise RuntimeError(f"server ignored Range (status {r.status})")
                with open(path, "ab") as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
        except Exception:
            time.sleep(min(0.5 * (2 ** min(attempt, 6)), 20))
    have = os.path.getsize(path) if os.path.exists(path) else 0
    return have >= expected


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def download_shard(name: str, dest: str) -> None:
    expected_size, expected_sha = SHARDS[name]
    final = os.path.join(dest, name)
    url = url_of(name)

    if os.path.exists(final) and os.path.getsize(final) == expected_size:
        got = sha256_file(final)
        if got == expected_sha:
            print(f"[ok] {name} already complete and sha256 verified", flush=True)
            return
        print(f"[bad] {name} sha256 {got} != {expected_sha}; re-downloading", flush=True)
        os.remove(final)

    total, etag = head_info(url)
    if total is None:
        raise RuntimeError(f"cannot determine size of {name}")
    if total != expected_size:
        raise RuntimeError(f"{name}: remote size {total} != expected {expected_size}")
    if etag and etag.lower() != expected_sha:
        print(f"[warn] {name}: remote etag {etag} != expected sha256; will verify bytes", flush=True)

    n = SEG_PER_FILE if total > 64 << 20 else 1
    step = total // n
    bounds = []
    for i in range(n):
        s = i * step
        e = total - 1 if i == n - 1 else (i + 1) * step - 1
        bounds.append((i, s, e))

    print(f"[start] {name} {total/1e9:.2f} GB in {n} ranges", flush=True)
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
        while not done.wait(20):
            cur = sum(os.path.getsize(f"{final}.seg{i}") for i in range(n)
                      if os.path.exists(f"{final}.seg{i}"))
            el = time.time() - t0
            rate = (cur - base) / el / 1e6
            base, t0 = cur, time.time()
            print(f"  {name}: {cur/1e9:.2f}/{total/1e9:.2f} GB "
                  f"({100*cur/total:5.1f}%) {rate:.1f} MB/s", flush=True)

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
    got_size = os.path.getsize(tmp)
    if got_size != total:
        raise RuntimeError(f"size mismatch after assemble: {got_size} != {total}")
    os.replace(tmp, final)
    for i in range(n):
        os.remove(f"{final}.seg{i}")

    got_sha = sha256_file(final)
    if got_sha != expected_sha:
        raise RuntimeError(f"sha256 mismatch for {name}: {got_sha} != {expected_sha}")
    print(f"[done] {name} {total/1e9:.2f} GB sha256 OK", flush=True)


def download_small(name: str, dest: str) -> None:
    final = os.path.join(dest, name)
    if os.path.exists(final) and os.path.getsize(final) > 0:
        print(f"[ok] {name} exists", flush=True)
        return
    url = url_of(name)
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=120) as r, open(final, "wb") as f:
                shutil.copyfileobj(r, f)
            print(f"[ok] {name}", flush=True)
            return
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                print(f"[skip] {name}: 404", flush=True)
                return
            time.sleep(1 + attempt)
        except Exception:
            time.sleep(1 + attempt)
    raise RuntimeError(f"failed to download {name}")


def main() -> int:
    dest = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DEST
    os.makedirs(dest, exist_ok=True)
    print(f"dest={dest}", flush=True)
    print(f"repo={REPO} revision={REVISION} source={ENDPOINT}", flush=True)

    for f in AUX:
        download_small(f, dest)
    for name in SHARDS:
        download_shard(name, dest)

    manifest = {
        "repo": REPO,
        "revision": REVISION,
        "source": ENDPOINT,
        "model": "MiniCPM5-15B-A2.5B",
        "dtype": "bfloat16",
        "files": {},
    }
    for name in AUX + list(SHARDS):
        p = os.path.join(dest, name)
        if os.path.exists(p):
            manifest["files"][name] = {
                "size": os.path.getsize(p),
                "sha256": sha256_file(p) if name.endswith(".safetensors") else None,
            }
    with open(os.path.join(dest, "download_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("ALL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
