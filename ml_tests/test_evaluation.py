import unittest

import matplotlib.pyplot as plt

from ml_engine.evaluation import confusion_plot, evaluate_model
from ml_tests.test_training import fitted


class EvaluationTests(unittest.TestCase):
    def test_evaluation(self):
        result = evaluate_model(*fitted())
        self.assertEqual(sum(map(sum, result["matrix"])), 12)
        self.assertEqual(result["report"]["accuracy"], 1.0)
        plt.close(confusion_plot(result))
