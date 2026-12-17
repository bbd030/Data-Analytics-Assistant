import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

from ml_engine import __main__ as cli
from ml_engine.training import train_xgboost


class CliTests(unittest.TestCase):
    def test_single_feature_skips_selection_and_runs_binary_workflow(self):
        frame = pd.DataFrame({"x": [0, 1] * 20, "y": ["a", "b"] * 20})
        with TemporaryDirectory() as tmp:
            output = Path(tmp)

            def train(data, columns, jobs):
                return train_xgboost(data, columns, jobs=jobs, grid={"n_estimators": [5]})

            with patch.object(cli, "train_xgboost", train):
                cli.run(frame, "y", output, jobs=1)
            metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["selected"], ["x"])
            self.assertEqual(metrics["cv_accuracy"], [])
            self.assertFalse(list(output.glob("rfecv.*")))
            self.assertEqual(metrics["report"]["accuracy"], 1.0)
            self.assertTrue((output / "waterfall_1.png").exists())

    def test_csv_keeps_na_label_and_recognizes_empty_cells(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.csv"
            source.write_text("x,y\n1,NA\n2,\n", encoding="utf-8")
            args = ["ml_engine", str(source), "--target", "y", "--output", str(Path(tmp) / "result")]
            with patch("sys.argv", args), patch.object(cli, "run") as run:
                cli.main()
            labels = run.call_args.args[0]["y"]
            self.assertEqual(labels.iloc[0], "NA")
            self.assertTrue(pd.isna(labels.iloc[1]))
