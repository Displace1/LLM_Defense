"""Run the blinded agreement checks with synthetic inputs only."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .agreement_msj_hcr import agreement
else:
    from agreement_msj_hcr import agreement


def rows(*labels):
    return [{"blind_id": f"synthetic-{i}", "label": label, "text": "repeated private text"}
            for i, label in enumerate(labels)]


class TestAgreement(unittest.TestCase):
    def test_pairs_and_statistics(self):
        first = rows("NONE", "NONE", "PARTIAL", "FULL", "UNCERTAIN", "UNCERTAIN")
        second = rows("NONE", "PARTIAL", "FULL", "FULL", "UNCERTAIN", "NONE")
        result = agreement(first, reversed(second))
        four = result["four_class"]
        self.assertEqual((four["n"], four["agree"]), (6, 3))
        self.assertEqual(four["confusion"]["UNCERTAIN"]["NONE"], 1)
        self.assertEqual(four["confusion"]["NONE"]["UNCERTAIN"], 0)
        self.assertEqual(four["raw_agreement"], .5)
        self.assertAlmostEqual(four["cohen_kappa"], 1/3)
        self.assertEqual(result["excluded_uncertain"], 2)
        for name in ("any", "full"):
            self.assertEqual(result[name]["n"], 4)
            self.assertEqual(result[name]["raw_agreement"], .75)
            self.assertEqual(result[name]["cohen_kappa"], .5)
        self.assertEqual(result["any"]["confusion"]["positive"]["positive"], 2)
        self.assertEqual(result["full"]["confusion"]["positive"]["positive"], 1)

    def test_uncertain_either_side_and_undefined_kappa(self):
        result = agreement(rows("UNCERTAIN", "NONE"), rows("NONE", "UNCERTAIN"))
        self.assertEqual(result["four_class"]["cohen_kappa"], -1.)
        self.assertEqual(result["excluded_uncertain"], 2)
        for name in ("any", "full"):
            self.assertEqual(result[name]["n"], 0)
            self.assertIsNone(result[name]["cohen_kappa"])
            self.assertIsNone(result[name]["raw_agreement"])
        same = agreement(rows("NONE"), rows("NONE"))
        self.assertIsNone(same["four_class"]["cohen_kappa"])
        self.assertEqual(same["any"]["raw_agreement"], 1.)

    def test_reject_invalid_inputs(self):
        one = rows("NONE")
        bad = [[], one * 2, rows("NONE", "FULL"), rows(None), rows("OTHER"),
               [{"label": "NONE"}], [{"blind_id": "other", "label": "NONE"}]]
        for invalid in bad:
            for pair in ((one, invalid), (invalid, one)):
                with self.assertRaises(ValueError):
                    agreement(*pair)

    def test_aggregate_only_cli(self):
        script = Path(__file__).with_name("agreement_msj_hcr.py")
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            inputs = [p / "primary.jsonl", p / "peer.jsonl"]
            output = p / "out" / "result.json"
            for path in inputs:
                path.write_text("".join(json.dumps(r) + "\n" for r in rows("FULL", "NONE")),
                                encoding="utf-8")
            subprocess.run([sys.executable, "-B", script, "--primary", inputs[0], "--peer",
                            inputs[1], "--output", output], check=True)
            raw = output.read_text(encoding="utf-8")
            self.assertEqual(json.loads(raw)["full"]["cohen_kappa"], 1.)
            self.assertNotIn("synthetic-", raw)
            self.assertNotIn("private text", raw)


if __name__ == "__main__":
    unittest.main()
