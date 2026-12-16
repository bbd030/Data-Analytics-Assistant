import unittest

import pandas as pd

from ml_engine.preprocessing import prepare_dataset


def example():
    return pd.DataFrame({"signal": [0, 1, 2] * 20, "noise": range(60), "label": list("cab") * 20})


class SplitTests(unittest.TestCase):
    def test_stratified(self):
        split = prepare_dataset(example(), "label")
        self.assertEqual(split.classes, ["a", "b", "c"])
        self.assertEqual(len(split.test), 12)
        self.assertEqual(list(split.test), ["signal", "noise"])
        self.assertTrue(split.train.index.intersection(split.test.index).empty)
        self.assertEqual(sorted(split.y_test), [0] * 4 + [1] * 4 + [2] * 4)

    def test_missing(self):
        with self.assertRaises(ValueError):
            prepare_dataset(example().mask(lambda frame: frame == 0), "label")
