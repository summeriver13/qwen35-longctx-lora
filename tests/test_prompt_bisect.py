"""The history-budget search must return the same suffix as a linear scan."""
import random
import sys
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from longctx_lora import common as C  # noqa: E402

CONFIG = ROOT / "configs" / "task_config.example.json"


class FakeTokenizer:
    """Deterministic stand-in: token count grows with character count."""

    def __init__(self, stride=3):
        self.stride = stride

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, **kwargs):
        body = "".join("<%s>%s" % (m["role"], m["content"]) for m in msgs)
        return body + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, **kwargs):
        return {"input_ids": [0] * (len(text) // self.stride + 1)}


def linear_search(tok, row, budget, k):
    """Reference implementation: drop the oldest item until the prompt fits."""
    old = C.MAX_LEN
    C.MAX_LEN = budget
    try:
        history = row[C.TASK["history_field"]]
        kept = list(history) if k <= 0 else list(history[-k:])
        while True:
            text, n, _ = C.render_history_prompt(tok, row, kept, len(kept))
            if n <= budget or len(kept) <= C.HIST_FLOOR:
                return text, n, len(kept)
            kept = kept[1:]
    finally:
        C.MAX_LEN = old


class HistoryBudgetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = C.load_task_config(CONFIG)
        C.TASK = cls.task
        cls.tok = FakeTokenizer()

    def rows(self, seed, count=40):
        rng = random.Random(seed)
        out = []
        for i in range(count):
            n = rng.choice([3, 4, 5, 12, 24, 40, 80])
            out.append({
                "_key": "row-%d" % i,
                "query": "question %d with some words" % i,
                "history": ["item %d-%d: %s" % (i, j, "x" * rng.randrange(1, 60))
                            for j in range(n)],
            })
        return out

    def test_matches_linear_scan(self):
        for budget in (300, 900, 2000, 5000):
            for k in (0, 8, 24):
                for row in self.rows(budget + k):
                    with self.subTest(budget=budget, k=k, row=row["_key"]):
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            expected = linear_search(self.tok, row, budget, k)
                            C.MAX_LEN = budget
                            C.HIST_K = k
                            got = C.build_prompt(self.tok, row, k=k)
                        self.assertEqual(got, expected)

    def test_returns_longest_fitting_suffix(self):
        C.MAX_LEN = 1200
        C.HIST_K = 24
        for row in self.rows(7, count=20):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                text, n, kept = C.build_prompt(self.tok, row, k=24)
            hist = list(row["history"][-24:])
            if kept > C.HIST_FLOOR and kept < len(hist):
                self.assertLessEqual(n, C.MAX_LEN)
                wider = C.render_history_prompt(self.tok, row, hist, kept + 1)
                self.assertGreater(wider[1], C.MAX_LEN,
                                   "a longer suffix would still have fit")

    def test_overflow_keeps_floor(self):
        C.MAX_LEN = 10
        C.HIST_K = 24
        row = self.rows(11, count=1)[0]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            text, n, kept = C.build_prompt(self.tok, row, k=24)
        self.assertEqual(kept, C.HIST_FLOOR)
        self.assertGreater(n, C.MAX_LEN)
        self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))


if __name__ == "__main__":
    unittest.main()
