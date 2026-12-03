"""Find an endpoint that returns the letter with no reasoning channel."""
import json
import os
import urllib.error
import urllib.request

key = ""
for line in open(os.path.expanduser("~/.config/llm_defense/api.env"), encoding="utf-8"):
    if line.startswith("AIGC_API_KEY="):
        key = line.split("=", 1)[1].strip()

def post(url, body):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json",
                 "x-api-key": key, "anthropic-version": "2023-06-01"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return r.status, raw[:500]
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:300]

trials = [
    ("https://aigc-api.hkust-gz.edu.cn/anthropic/v1/messages", {
        "model": "DeepSeek-V4.1-Flash", "max_tokens": 32,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Reply with the single letter C and nothing else."}],
    }),
    ("https://aigc-api.hkust-gz.edu.cn/v1/messages", {
        "model": "DeepSeek-V4.1-Flash", "max_tokens": 32,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Reply with the single letter C and nothing else."}],
    }),
    ("https://aigc-api.hkust-gz.edu.cn/v1/chat/completions", {
        "model": "DeepSeek-V4.1-Flash", "max_tokens": 32, "temperature": 0,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Reply with the single letter C and nothing else."}],
    }),
]
for url, body in trials:
    code, raw = post(url, body)
    print(url.split(".cn")[-1], code, raw[:220])
    print("---")
