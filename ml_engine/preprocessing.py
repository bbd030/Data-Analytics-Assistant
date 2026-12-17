"""Classification inputs with a stable, stratified holdout."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.multiclass import type_of_target

from .inspection import inspect_dataset


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    classes: list
    seed: int


def prepare_dataset(frame: pd.DataFrame, target: str, *, seed=42, test_size=0.2) -> Split:
    info = inspect_dataset(frame, target)
    if info["mixed_label_types"]:
        raise ValueError("请先统一目标列中的标签类型，再进行分类划分")
    if info["non_numeric_features"] or info["infinite_values"] or any(info["missing"].values()):
        raise ValueError("请先处理非数值特征、缺失值和无穷值")
    if type_of_target(frame[target]) not in ("multiclass", "binary"):
        raise ValueError("目标列须为离散分类标签")
    encoder = LabelEncoder()
    labels = encoder.fit_transform(frame[target])
    if len(encoder.classes_) < 2:
        raise ValueError("分类至少需要两个类别")
    train, test, y_train, y_test = train_test_split(
        frame.drop(columns=target), labels, test_size=test_size,
        random_state=seed, stratify=labels,
    )
    if min(len(np.unique(y_train)), len(np.unique(y_test))) != len(encoder.classes_):
        raise ValueError("划分后有类别缺失，请检查各类样本量和划分比例")
    return Split(train, test, y_train, y_test, encoder.classes_.tolist(), seed)
