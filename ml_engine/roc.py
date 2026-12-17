"""One-vs-rest ROC and the coursework's interpolated macro-average curve."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, roc_curve

from .preprocessing import Split


def roc_plot(data: Split, model):
    probabilities = model.predict_proba(data.test[list(model.feature_names_in_)])
    curves = [roc_curve(data.y_test == label, probabilities[:, label])[:2]
              for label in range(len(data.classes))]
    grid = np.unique(np.concatenate([x for x, _ in curves]))
    average = np.mean([np.interp(grid, x, y) for x, y in curves], axis=0)
    scores = {}
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    for label, (x, y) in enumerate(curves):
        scores[str(label)] = float(auc(x, y))
        ax.plot(x, y, label=f"Class {label} (AUC {scores[str(label)]:.4f})")
    scores["macro"] = float(auc(grid, average))
    ax.plot(grid, average, color="black", linestyle=":", linewidth=2.5,
            label=f"Macro average (AUC {scores['macro']:.4f})")
    ax.plot([0, 1], [0, 1], "--", color="0.6")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="XGBoost ROC")
    ax.legend(loc="lower right")
    return scores, fig
