"""Train a classifier using the selected columns in their original order."""

import numpy as np
from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

from .preprocessing import Split


COURSE_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.01, 0.02, 0.05, 0.1],
}


def train_xgboost(data: Split, features, *, grid=None, folds=5, jobs=2) -> GridSearchCV:
    columns = list(features)
    if not columns or len(set(columns)) != len(columns) or not set(columns) <= set(data.train):
        raise ValueError("请提供有效且不重复的训练特征")
    if folds < 2 or np.bincount(data.y_train).min() < folds:
        raise ValueError("每个训练类别的记录数必须覆盖所有交叉验证折")
    multiclass = len(data.classes) > 2
    objective = {"objective": "multi:softmax", "num_class": len(data.classes)} if multiclass else {
        "objective": "binary:logistic"
    }
    model = XGBClassifier(
        **objective, booster="gbtree", max_leaves=127, random_state=data.seed,
        colsample_bytree=0.6, subsample=0.7, n_jobs=1,
        eval_metric="mlogloss" if multiclass else "logloss",
    )
    search = GridSearchCV(
        model, COURSE_GRID if grid is None else grid,
        scoring="neg_log_loss", cv=folds, n_jobs=jobs, error_score="raise",
    )
    return search.fit(data.train[columns], data.y_train)
