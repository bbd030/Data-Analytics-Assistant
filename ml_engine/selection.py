"""Fit feature selection on training data only."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold

from .preprocessing import Split


def select_features(data: Split, folds=5) -> RFECV:
    if folds < 2 or np.bincount(data.y_train).min() < folds:
        raise ValueError("交叉验证折数须至少为 2，且不超过训练集中最小类别的样本数")
    selector = RFECV(
        RandomForestClassifier(random_state=data.seed, n_jobs=1),
        step=1, cv=StratifiedKFold(folds), scoring="accuracy",
    )
    return selector.fit(data.train, data.y_train)


def selection_plot(selector: RFECV):
    scores = selector.cv_results_
    counts = np.arange(1, len(scores["mean_test_score"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    for key, values in scores.items():
        if key.startswith("split") and key.endswith("_test_score"):
            ax.plot(counts, values, color="0.75", linewidth=1)
    ax.plot(counts, scores["mean_test_score"], color="black", linewidth=2, label="Mean CV accuracy")
    ax.axvline(selector.n_features_, color="#d44836", linestyle="--",
               label=f"Optimal = {selector.n_features_}")
    ax.set(xlabel="Number of selected features", ylabel="Accuracy", title="Random forest RFECV")
    ax.legend()
    return fig
