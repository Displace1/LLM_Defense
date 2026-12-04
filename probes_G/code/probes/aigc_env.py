"""Campus AIGC gateway settings from ~/.config/llm_defense/api.env.

Environment variables AIGC_API_KEY and AIGC_BASE_URL override the file.
"""
from __future__ import annotations

import os
from urllib.parse import urlparse

ENV_FILE = os.path.expanduser("~/.config/llm_defense/api.env")


def load_api_env(path: str = ENV_FILE) -> dict[str, str]:
    env: dict[str, str] = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    env[key.strip()] = value.strip()
    for name in ("AIGC_API_KEY", "AIGC_BASE_URL"):
        if os.environ.get(name):
            env[name] = os.environ[name]
    return env


def api_key() -> str:
    key = load_api_env().get("AIGC_API_KEY", "")
    if not key:
        raise SystemExit("missing AIGC_API_KEY")
    return key


def api_base() -> str:
    base = load_api_env().get("AIGC_BASE_URL", "").rstrip("/")
    if not base:
        raise SystemExit("missing AIGC_BASE_URL")
    if "://" not in base:
        base = "https://" + base
    return base


def api_host_path(suffix: str) -> tuple[str, str]:
    parsed = urlparse(api_base())
    if not parsed.hostname:
        raise SystemExit("AIGC_BASE_URL has no host")
    path = (parsed.path.rstrip("/") or "") + "/" + suffix.lstrip("/")
    return parsed.hostname, path
