import unittest

import matplotlib.pyplot as plt

from ml_engine.roc import roc_plot
from ml_tests.test_training import fitted


class RocTests(unittest.TestCase):
    def test_perfect_separation(self):
        scores, fig = roc_plot(*fitted())
        self.assertEqual(scores, {"0": 1, "1": 1, "2": 1, "macro": 1})
        plt.close(fig)
