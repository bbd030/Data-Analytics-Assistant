"""Evaluate the held-out split using the same fitted classifier."""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from .preprocessing import Split


def evaluate_model(data: Split, model) -> dict:
    predictions = model.predict(data.test[list(model.feature_names_in_)])
    labels = np.arange(len(data.classes))
    return {
        "classes": data.classes,
        "report": classification_report(data.y_test, predictions, labels=labels,
                                        output_dict=True, zero_division=0),
        "matrix": confusion_matrix(data.y_test, predictions, labels=labels).tolist(),
    }


def confusion_plot(evaluation):
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    sns.heatmap(evaluation["matrix"], annot=True, cmap="YlGnBu", fmt="d", ax=ax)
    ax.set(xlabel="Predicted class (encoded)", ylabel="True class (encoded)",
           title="XGBoost confusion matrix")
    return fig
