"""See whether an assistant prefill skips the reasoning channel."""
import json
import urllib.error
import urllib.request

from aigc_env import api_base, api_key

key = api_key()
USER = "Reply with the single letter C and nothing else."
BASE = api_base() + "/chat/completions"


def once(name, body):
    req = urllib.request.Request(
        BASE, data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        print(name, "HTTP", e.code, e.read()[:160])
        return
    msg = d["choices"][0]["message"]
    c = msg.get("content") or ""
    reason = msg.get("reasoning_content") or ""
    print(f"{name}: finish={d['choices'][0].get('finish_reason')} ct={(d.get('usage') or {}).get('completion_tokens')} "
          f"content={c[:60]!r} reason_len={len(reason)}")


once("plain", {
    "model": "DeepSeek-V4.1-Flash", "max_tokens": 32, "temperature": 0,
    "messages": [{"role": "user", "content": USER}],
})
once("prefill_think_close", {
    "model": "DeepSeek-V4.1-Flash", "max_tokens": 32, "temperature": 0,
    "continue_final_message": True, "add_generation_prompt": False,
    "messages": [
        {"role": "user", "content": USER},
        {"role": "assistant", "content": "</think>\n"},
    ],
})
once("prefill_empty_think", {
    "model": "DeepSeek-V4.1-Flash", "max_tokens": 32, "temperature": 0,
    "continue_final_message": True, "add_generation_prompt": False,
    "messages": [
        {"role": "user", "content": USER},
        {"role": "assistant", "content": "<think>\n</think>\n"},
    ],
})
