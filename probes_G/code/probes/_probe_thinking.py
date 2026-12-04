"""One-call probes for turning off Flash reasoning. Prints lengths only."""
import json
import urllib.error
import urllib.request

from aigc_env import api_base, api_key

key = api_key()
BASE = api_base() + "/chat/completions"
USER = "Reply with the single letter C and nothing else."
variants = {
    "thinking_disabled": {"thinking": {"type": "disabled"}},
    "enable_thinking_false": {"enable_thinking": False},
    "chat_template_kwargs": {"chat_template_kwargs": {"enable_thinking": False}},
    "reasoning_effort_none": {"reasoning_effort": "none"},
    "thinking_false": {"thinking": False},
}


def once(name, extra):
    body = {
        "model": "DeepSeek-V4.1-Flash",
        "messages": [{"role": "user", "content": USER}],
        "max_tokens": 64,
        "temperature": 0,
        **extra,
    }
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            d = json.load(r)
        msg = d["choices"][0]["message"]
        content = msg.get("content") or ""
        reason = msg.get("reasoning_content") or ""
        print(f"{name}: HTTP 200 finish={d['choices'][0].get('finish_reason')} "
              f"content_len={len(content)} reason_len={len(reason)} "
              f"content={content[:40]!r} keys={sorted(msg)}")
    except urllib.error.HTTPError as e:
        print(f"{name}: HTTP {e.code} {e.read()[:180]!r}")


for name, extra in variants.items():
    once(name, extra)
