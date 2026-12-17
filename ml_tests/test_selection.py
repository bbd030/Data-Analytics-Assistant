import unittest

import matplotlib.pyplot as plt

from ml_engine.preprocessing import prepare_dataset
from ml_engine.selection import select_features, selection_plot
from ml_tests.test_split import example


class SelectionTests(unittest.TestCase):
    def test_select(self):
        selector = select_features(prepare_dataset(example(), "label"), folds=2)
        self.assertEqual(list(selector.get_feature_names_out()), ["signal"])
        fig = selection_plot(selector)
        self.assertEqual(len(fig.axes[0].lines), 4)
        plt.close(fig)
