"""Task config loading, placeholder filling and metric shape."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from longctx_lora import common as C  # noqa: E402

CONFIG = ROOT / "configs" / "task_config.example.json"


class TaskConfigTest(unittest.TestCase):
    def test_example_config_loads(self):
        task = C.load_task_config(CONFIG)
        self.assertEqual(len(task["labels"]), 4)
        self.assertIn(task["primary_label"], task["labels"])
        self.assertEqual(task["files"]["features"], "features.jsonl")

    def test_missing_key_fails(self):
        raw = json.loads(CONFIG.read_text(encoding="utf-8"))
        del raw["answer_template"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(SystemExit):
                C.load_task_config(path)

    def test_answer_template_needs_label_slot(self):
        raw = json.loads(CONFIG.read_text(encoding="utf-8"))
        raw["answer_template"] = "no slot here"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            with self.assertRaises(SystemExit):
                C.load_task_config(path)

    def test_fill_is_single_pass(self):
        C.TASK = C.load_task_config(CONFIG)
        text = C._fill("{question}", question='literal "{n}" stays')
        self.assertEqual(text, 'literal "{n}" stays')
        rendered = C._fill(C.TASK["user_template"], n=3, history="a\nb", question="q")
        self.assertIn("(3 items)", rendered)
        self.assertTrue(rendered.endswith("q"))

    def test_answer_text(self):
        C.TASK = C.load_task_config(CONFIG)
        self.assertEqual(C.answer_text("ClassB"), '{"label": "ClassB"}')

    def test_metrics_shape(self):
        C.TASK = C.load_task_config(CONFIG)
        pred = {"a": "ClassA", "b": "ClassB", "c": "ClassA"}
        gold = {"a": "ClassA", "b": "ClassB", "c": "ClassB"}
        m = C.metrics(pred, gold)
        self.assertEqual(m["n"], 3)
        self.assertEqual(m["pred_dist"]["ClassA"], 2)
        self.assertEqual(m["gold_dist"]["ClassB"], 2)
        self.assertEqual(set(m["per_class"]), set(C.TASK["labels"]))
        self.assertAlmostEqual(m["primary_class_share"], round(2 / 3, 4))
        self.assertGreater(m["macro_f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
