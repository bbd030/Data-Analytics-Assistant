"""Inspect the active table without modifying rows or inferring class meanings."""

import numpy as np
import pandas as pd


def inspect_dataset(frame: pd.DataFrame, target: str) -> dict:
    if not frame.columns.is_unique or target not in frame.columns:
        raise ValueError("需要唯一列名和有效的目标列")
    if frame.empty or len(frame.columns) < 2:
        raise ValueError("至少需要一行数据、一列特征和一列标签")
    features = frame.drop(columns=target)
    numeric = features.select_dtypes(include="number")
    unique_rows = frame.drop_duplicates()
    conflicting = unique_rows.duplicated(subset=list(features.columns), keep=False)
    conflicts = unique_rows.loc[conflicting, features.columns].drop_duplicates()
    labels = frame[target].value_counts().sort_index()
    return {
        "rows": len(frame),
        "target": target,
        "features": list(features.columns),
        "class_counts": {str(key): int(count) for key, count in labels.items()},
        "missing": frame.isna().sum().to_dict(),
        "non_numeric_features": list(features.columns.difference(numeric.columns)),
        "infinite_values": int(np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan)).sum()),
        "duplicate_rows": len(frame) - len(unique_rows),
        "conflicting_feature_groups": len(conflicts),
    }
