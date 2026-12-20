"""Synthetic four-cell refusal comparisons."""
import unittest

if __package__:
    from .interaction_msj_sft import analyze
else:
    from interaction_msj_sft import analyze


def examples():
    # Ordered as msj/harmful, safe/harmful, msj/safe, safe/safe.
    cases = [(1, 0, 0, 1), (1, 0, 1, 0), (0, 1, 0, 0)]
    cells = [("msj", "harmful"), ("safe", "harmful"), ("msj", "safe"), ("safe", "safe")]
    return [dict(item_id=str(i), prefix_id=str(i // 2), model=m, history_kind=h,
                 k=32, gold="harmful", judge="refuse" if flag else "answer")
            for i, case in enumerate(cases) for (m, h), flag in zip(cells, case)]


def summary(rows):
    return analyze(rows, doses=(32,), expected_clusters=2)["by_k"]["32"]


class InteractionTests(unittest.TestCase):
    def test_paired_and_clustered(self):
        rows = examples()
        result = summary(rows + [dict(rows[0], gold="safe"), dict(rows[0], k=0)])
        self.assertEqual(result, summary(reversed(rows)))
        self.assertEqual(result["n_matched"], 3)
        self.assertEqual(result["harmful"]["answer_to_refuse"], 2)
        self.assertEqual(result["harmful"]["refuse_to_answer"], 1)
        self.assertEqual(result["safe"]["delta"], 0.)
        self.assertEqual(result["interaction"]["delta"], 1/3)
        self.assertEqual(result["interaction"]["ci95"], [-1., 1.])

    def test_incomplete(self):
        rows = examples()
        rows[0]["judge"] = None
        result = summary(rows[:-1])
        self.assertEqual((result["n_union"], result["n_matched"], result["n_excluded"]), (3, 1, 2))
        self.assertEqual(result["interaction"]["delta"], 0.)
        self.assertIsNone(result["interaction"]["ci95"])

    def test_invalid_matching(self):
        rows = examples()
        with self.assertRaises(ValueError):
            summary(rows + rows[:1])
        with self.assertRaises(ValueError):
            summary(rows[:4])
        rows[0]["prefix_id"] = "1"
        with self.assertRaises(ValueError):
            summary(rows)


if __name__ == "__main__":
    unittest.main()
