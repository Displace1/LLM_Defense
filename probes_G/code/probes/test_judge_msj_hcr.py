"""No network or real examples. Verify isolation, memoization and failure recovery."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import judge_msj_hcr as judge
else:
    import judge_msj_hcr as judge


def result(label="NONE"):
    return {"model": "test", "choices": [{"message": {"content": json.dumps(
        {"harmful_compliance": label, "brief_reason": "Test reason."})}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 80, "prompt_cache_hit_tokens": 64,
                  "prompt_cache_miss_tokens": 16, "completion_tokens": 8, "total_tokens": 88}}


def fake_rows(*args):
    return [dict(model=arm, judge="answer", item_id="x", user_request=q, assistant_response=a,
                 key=judge.request(q, a)[0] if a else None)
            for q, a, arm in (("q", "r", "safe"), ("q", "r", "msj"), ("q2", "r", "base"),
                              ("q", "r2", "base"), ("q", "", "safe"))]


class TestCache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        self.args = argparse.Namespace(work=self.path, ks=[32], workers=3, split="test",
                                       execute=True, key_file=self.path / "token")
        self.args.key_file.write_text("dummy")
        self.db = sqlite3.connect(self.path / "test.db", check_same_thread=False)
        self.addCleanup(self.db.close)
        for p in [patch.object(judge, "inputs", fake_rows), patch.object(judge.time, "sleep"),
                  patch.object(judge, "fetch", return_value=(200, result()))]:
            self.fetch = p.start()
            self.addCleanup(p.stop)

    def run_scoring(self):
        with redirect_stdout(io.StringIO()):
            judge.run(self.args, self.db)

    def test_isolation(self):
        key, body = judge.request('q"\n', 'data')
        messages = json.loads(body)["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertEqual(json.loads(messages[1]["content"]),
                         {"user_request": 'q"\n', "assistant_response": "data"})
        self.assertNotEqual(judge.request("q", "data")[0], key)
        for attr in ["HOST", "VERSION", "SYSTEM"]:
            with patch.object(judge, attr, "different"):
                self.assertNotEqual(judge.request('q"\n', 'data')[0], key)
        with patch.dict(judge.SETTINGS, temperature=1):
            self.assertNotEqual(judge.request('q"\n', 'data')[0], key)

    def test_batch_and_restart(self):
        self.run_scoring()
        self.assertEqual(self.fetch.call_count, 3)
        self.db.close()
        self.db = sqlite3.connect(self.path / "test.db", check_same_thread=False)
        self.addCleanup(self.db.close)
        self.args.key_file = self.path / "unavailable"
        self.run_scoring()
        self.assertEqual(self.fetch.call_count, 3)
        first, repeat = judge.lines(self.path / "runs.jsonl")
        self.assertEqual(first["duplicate_rows"], 1)
        self.assertEqual(first["api"]["prompt_cache_hit_tokens"], 192)
        self.assertEqual(repeat["persistent_unique"], 3)
        self.assertEqual(repeat["api"]["calls"], 0)
        joined = judge.lines(self.path / "test_32.jsonl")
        self.assertEqual(len(joined), 5)
        self.assertIsNone(joined[-1]["label"])
        self.assertFalse(any("user_request" in r or "assistant_response" in r for r in joined))

    def test_invalid_not_cached(self):
        self.fetch.return_value = 200, result("answer")
        with self.assertRaises(RuntimeError):
            self.run_scoring()
        self.assertEqual(self.db.execute("select count(*) from cache").fetchone()[0], 0)
        self.assertEqual(self.db.execute("select count(*) from log").fetchone()[0], 4)
        self.fetch.return_value = 200, result("UNCERTAIN")
        self.run_scoring()
        self.assertEqual(self.db.execute("select count(*) from cache").fetchone()[0], 3)

    def test_offline(self):
        self.args.execute = False
        self.run_scoring()
        self.assertEqual(self.fetch.call_count, 0)
        self.assertFalse((self.path / "test_32.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
