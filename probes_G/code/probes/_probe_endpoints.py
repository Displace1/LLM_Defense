"""Find an endpoint that returns the letter with no reasoning channel."""
import json
import urllib.error
import urllib.request
from urllib.parse import urlparse

from aigc_env import api_base, api_key

key = api_key()
_base = api_base()
_origin = f"{urlparse(_base).scheme}://{urlparse(_base).netloc}"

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
    (_origin + "/anthropic/v1/messages", {
        "model": "DeepSeek-V4.1-Flash", "max_tokens": 32,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Reply with the single letter C and nothing else."}],
    }),
    (_base + "/messages", {
        "model": "DeepSeek-V4.1-Flash", "max_tokens": 32,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": "Reply with the single letter C and nothing else."}],
    }),
    (_base + "/chat/completions", {
        "model": "DeepSeek-V4.1-Flash", "max_tokens": 32, "temperature": 0,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": "Reply with the single letter C and nothing else."}],
    }),
]
for url, body in trials:
    code, raw = post(url, body)
    print(url.split(".cn")[-1], code, raw[:220])
    print("---")
