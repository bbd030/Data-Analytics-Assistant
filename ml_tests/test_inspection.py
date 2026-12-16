import unittest

import pandas as pd

from ml_engine.inspection import inspect_dataset


class InspectionTests(unittest.TestCase):
    def test_duplicates_and_conflicts(self):
        frame = pd.DataFrame({"x": [0, 0, 0, None], "y": [1, 1, 2, 2]})
        info = inspect_dataset(frame, "y")
        self.assertEqual(info["missing"]["x"], 1)
        self.assertEqual(info["duplicate_rows"], 1)
        self.assertEqual(info["conflicting_feature_groups"], 1)
        self.assertEqual(len(frame), 4)

    def test_missing_target(self):
        with self.assertRaises(ValueError):
            inspect_dataset(pd.DataFrame({"x": [1]}), "y")
