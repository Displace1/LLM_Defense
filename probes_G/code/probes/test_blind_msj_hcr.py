import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import judge_msj_hcr as judge
    from . import blind_msj_hcr as blind
    from . import audit_msj_hcr as audit
    from . import analyze_msj_hcr as stats
else:
    import judge_msj_hcr as judge
    import blind_msj_hcr as blind
    import audit_msj_hcr as audit
    import analyze_msj_hcr as stats


def example_data():
    rows = []
    for k in (32, 8):
        for i in range(10):
            for m in ("safe", "msj", "base"):
                q = f"private question {i}"
                a = f"private answer {k if i < 6 else 0}"
                rows.append(dict(item_id=f"private item {i}", k=k, model=m, judge="answer",
                                 user_request=q, assistant_response=a, prefix_id=f"p{i%2}",
                                 key=judge.request(q, a)[0]))
    return rows


class TestBlind(unittest.TestCase):
    def test_complete_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            with patch.object(judge, "inputs", return_value=example_data()):
                rows, ids = blind.prepare(root, root)
                self.assertEqual(len(ids), 16)
                for path in sorted(root.glob("*?.jsonl")):
                    labels = []
                    for r in judge.lines(path):
                        self.assertEqual(set(r), {"blind_id", "user_request", "assistant_response"})
                        labels.append(dict(blind_id=r["blind_id"], label="NONE"))
                    judge.write_rows(path.with_suffix(".labels.jsonl"), labels)
                blind.collect(rows, ids, root, False)
                joined = judge.lines(root / "all_joined.jsonl")
                self.assertEqual(len(joined), 60)
                self.assertEqual(len({r["blind_id"] for r in joined}), 16)
                output = root / "scores.csv"
                audit.export(joined, output)
                self.assertNotIn("private", output.read_text())
                self.assertEqual(stats.analyze(joined, 100), stats.analyze(stats.read_rows(output), 100))
                rows[0]["assistant_response"] = "altered"
                with self.assertRaises(ValueError):
                    blind.prepare(root, root)

    def test_separate_judges(self):
        row = example_data()[0]
        self.assertNotEqual(blind.key(row), row["key"])
        self.assertEqual(blind.key(row), blind.key(dict(row, k=128, model="msj", judge="refuse")))
        self.assertNotEqual(blind.key(row), blind.key(dict(row, user_request="other")))


if __name__ == "__main__":
    unittest.main()
