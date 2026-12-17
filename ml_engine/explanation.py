"""Explain tree outputs in raw score space, using original row order."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def explain_model(frame, model, sample_index=1):
    selected = frame[list(model.feature_names_in_)]
    if not 0 <= sample_index < len(selected):
        raise ValueError("样本位置超过表格范围")
    values = shap.TreeExplainer(model)(selected)
    if values.values.ndim == 2:
        # The binary logistic margin for the other class is its negative.
        values = shap.Explanation(
            values=np.stack([-values.values, values.values], axis=-1),
            base_values=np.stack([-values.base_values, values.base_values], axis=-1),
            data=selected.to_numpy(), feature_names=list(selected.columns),
        )
    importance = pd.DataFrame(
        np.abs(values.values).mean(axis=0), index=selected.columns,
        columns=[f"Class {label}" for label in model.classes_],
    )
    importance = importance.loc[importance.sum(axis=1).sort_values().index]
    return importance, values[sample_index]


def contribution_plot(importance):
    fig, ax = plt.subplots(figsize=(11, max(5, 0.4 * len(importance))), layout="constrained")
    importance.plot.barh(stacked=True, ax=ax, color=["#167a76", "#e39332", "#5168b2"])
    ax.set(xlabel="Mean absolute SHAP value (raw score)", title="Global feature contributions")
    return fig


def waterfall_plot(sample, label):
    ax = shap.plots.waterfall(sample[:, label], show=False, max_display=12)
    figure = ax.get_figure()
    figure.set_size_inches(11, 8)
    figure.suptitle(f"Class {label} — raw score contributions")
    return figure
