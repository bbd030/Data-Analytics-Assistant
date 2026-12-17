import unittest

from ml_engine.preprocessing import prepare_dataset
from ml_engine.training import train_xgboost
from ml_tests.test_split import example


def fitted():
    split = prepare_dataset(example(), "label")
    search = train_xgboost(split, ["signal"], grid={"n_estimators": [5]}, folds=2, jobs=1)
    return split, search.best_estimator_


class TrainingTests(unittest.TestCase):
    def test_training(self):
        data, model = fitted()
        self.assertEqual(list(model.feature_names_in_), ["signal"])
        self.assertEqual(model.predict_proba(data.test[["signal"]]).shape, (12, 3))
