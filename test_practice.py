"""The exercise must work from the two allowed splits and never reuse a run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from scripts.practice_lora import ROOT, Recorder, new_directory, samples


class LessonTests(unittest.TestCase):
    def test_independent_runs(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            first = new_directory(base, "8")
            marker = first / "report.json"
            marker.write_text('{"previous": true}')
            second = new_directory(base, "8")
            self.assertNotEqual(first, second)
            self.assertTrue(json.loads(marker.read_text())["previous"])
            self.assertEqual(list(second.iterdir()), [])

    def test_input_scope(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "datasets"
            data.mkdir()
            for name in ["train.jsonl", "valid.jsonl"]:
                (data / name).write_bytes((ROOT / "datasets" / name).read_bytes())
            self.assertEqual(list(map(len, samples(data.parent))), [192, 16])
            rows = (data / "valid.jsonl").read_text().splitlines()
            rows[0] = (data / "train.jsonl").read_text().splitlines()[0]
            (data / "valid.jsonl").write_text("\n".join(rows))
            with self.assertRaises(ValueError):
                samples(data.parent)

    def test_updates_and_labels(self):
        with TemporaryDirectory() as tmp:
            log = Recorder(Path(tmp) / "events.jsonl")
            log.on_val_loss_report(dict(iteration=7, val_loss=0.123))
            log.on_train_loss_report(dict(iteration=8, train_loss=0.456, peak_memory=2.5))
            self.assertEqual(log.rows[0]["display"], 8)
            self.assertEqual([e["updates"] for e in log.rows], [7, 8])
            self.assertEqual([json.loads(s) for s in log.target.read_text().splitlines()], log.rows)
            with self.assertRaises(ValueError):
                log.on_val_loss_report(dict(iteration=9, val_loss=float("nan")))


if __name__ == "__main__":
    unittest.main()
