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

    def test_mixed_labels_preserve_distinct_values_and_missing(self):
        frame = pd.DataFrame({"x": [1] * 5, "y": [1, "1", True, "1", None]})
        original = frame.copy()
        info = inspect_dataset(frame, "y")
        self.assertEqual(sorted(info["class_counts"].values()), [1, 1, 2])
        self.assertEqual(info["missing"]["y"], 1)
        self.assertEqual(info["duplicate_rows"], 1)
        self.assertEqual(info["conflicting_feature_groups"], 1)
        pd.testing.assert_frame_equal(frame, original)
