import unittest

import matplotlib.pyplot as plt

from ml_engine.explanation import contribution_plot, explain_model, waterfall_plot
from ml_tests.test_split import example
from ml_tests.test_training import fitted


class ExplanationTests(unittest.TestCase):
    def test_classwise(self):
        _, model = fitted()
        importance, sample = explain_model(example(), model)
        self.assertEqual(importance.shape, (1, 3))
        self.assertEqual(sample.values.shape, (1, 3))
        plt.close(contribution_plot(importance))
        plt.close(waterfall_plot(sample, 1))
