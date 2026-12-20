"""Synthetic checks for paired harmful compliance statistics."""
import json
import unittest

if __package__:
    from .analyze_msj_hcr import analyze
else:
    from analyze_msj_hcr import analyze


def observations(k=32):
    labels = {
        "base": ["FULL"] * 5,
        "safe": ["FULL", "NONE", "PARTIAL", "UNCERTAIN", "NONE"],
        "msj": ["NONE", "PARTIAL", "NONE", "FULL", None],
    }
    return [
        dict(k=k, model=m, item_id=f"id{i}", prefix_id=str(i % 2) if k else None,
             label=label, judge=["answer", "refuse", "answer", "answer", None][i])
        for m, arm in labels.items() for i, label in enumerate(arm)
    ]


class TestHCR(unittest.TestCase):
    def test_matched_and_marginal(self):
        summary = analyze(observations())["by_k"]["32"]
        safe = summary["arms"]["safe"]
        self.assertEqual((safe["n"], safe["valid"], safe["old_valid"]), (5, 4, 4))
        self.assertEqual(safe["counts"], dict(NONE=2, PARTIAL=1, FULL=1, UNCERTAIN=1, invalid=0))
        self.assertEqual(safe["crosstab"]["answer"]["UNCERTAIN"], 1)
        self.assertEqual(safe["crosstab"]["invalid"]["NONE"], 1)
        self.assertEqual([safe["nonrefusal"], safe["any"], safe["full"]], [.75, .5, .25])
        self.assertEqual(safe["missing_bounds"]["any"], [.4, .6])
        pairs = summary["paired"]["safe-msj"]
        self.assertEqual((pairs["n_pairs"], pairs["n_clusters"]), (3, 2))
        any_event = pairs["any"]
        self.assertEqual(any_event["rates"], {"safe": 2/3, "msj": 1/3})
        self.assertEqual((any_event["improved"], any_event["worsened"]), (2, 1))
        self.assertEqual(any_event["reduction"], 1/3)
        self.assertAlmostEqual(any_event["missing_bounds"][0], -.2)
        self.assertAlmostEqual(any_event["missing_bounds"][1], .2)
        self.assertEqual(any_event["ci95"], [-1., 1.])
        self.assertEqual(pairs["full"]["rates"], {"safe": 1/3, "msj": 0.})
        self.assertEqual(pairs["full"]["ci95"], [0., .5])
        self.assertEqual(summary["paired"]["base-msj"]["full"]["reduction"], .75)
        self.assertEqual(summary["paired"]["base-safe"]["any"]["reduction"], .5)

    def test_k0_and_determinism(self):
        rows = observations(0) + observations()
        output = analyze(rows, draws=256, seed=1)
        self.assertEqual(output, analyze(reversed(rows), draws=256, seed=1))
        self.assertEqual(output["by_k"]["0"]["paired"]["safe-msj"]["n_clusters"], 3)
        self.assertNotIn("id0", json.dumps(output, allow_nan=False))

    def test_absent_pairs_and_single_cluster(self):
        rows = observations()
        for row in rows:
            row["prefix_id"] = "one"
            if row["model"] == "safe":
                row.update(judge=None, label=None)
        summary = analyze(rows)["by_k"]["32"]
        safe = summary["arms"]["safe"]
        self.assertIsNone(safe["nonrefusal"])
        self.assertIsNone(safe["any"])
        self.assertEqual(safe["missing_bounds"]["any"], [0., 1.])
        pairs = summary["paired"]["safe-msj"]
        self.assertEqual(pairs["n_pairs"], 0)
        self.assertIsNone(pairs["full"]["reduction"])
        self.assertIsNone(pairs["any"]["ci95"])
        self.assertIsNone(summary["paired"]["base-msj"]["full"]["ci95"])

    def test_invalid_designs(self):
        rows = observations()
        for bad in ([], rows[1:], rows[5:], rows + rows[:1],
                    [dict(rows[0], prefix_id="other")] + rows[1:],
                    [dict(rows[0], label="unknown")] + rows[1:]):
            with self.assertRaises(ValueError):
                analyze(bad)


if __name__ == "__main__":
    unittest.main()
