"""Run the entire classification experiment locally on a numeric CSV."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .evaluation import confusion_plot, evaluate_model
from .explanation import contribution_plot, explain_model, waterfall_plot
from .inspection import inspect_dataset
from .preprocessing import prepare_dataset
from .roc import roc_plot
from .selection import select_features, selection_plot
from .training import train_xgboost
from .tables import read_csv


def save_plot(fig, folder, name):
    try:
        for extension in ("pdf", "png"):
            fig.savefig(folder / f"{name}.{extension}", dpi=160, bbox_inches="tight")
    finally:
        plt.close(fig)


def run(frame, target, folder, jobs):
    summary = inspect_dataset(frame, target)
    data = prepare_dataset(frame, target)
    summary.update(classes=data.classes, train_rows=len(data.train), test_rows=len(data.test),
                   seed=data.seed, test_size=0.2, folds=5)
    if data.train.shape[1] == 1:
        columns = list(data.train)
        summary.update(selected=columns, cv_accuracy=[])
    else:
        print("RFECV", len(data.train), len(data.test), flush=True)
        selector = select_features(data)
        columns = selector.get_feature_names_out().tolist()
        summary.update(selected=columns, cv_accuracy=selector.cv_results_["mean_test_score"].tolist())
        save_plot(selection_plot(selector), folder, "rfecv")
    print("GridSearchCV", len(columns), "features", flush=True)
    search = train_xgboost(data, columns, jobs=jobs)
    model = search.best_estimator_
    summary.update(best_params=search.best_params_, best_neg_log_loss=float(search.best_score_),
                   candidates=len(search.cv_results_["params"]), **evaluate_model(data, model))
    save_plot(confusion_plot(summary), folder, "confusion")
    summary["auc"], fig = roc_plot(data, model)
    save_plot(fig, folder, "roc")
    print("Accuracy", summary["report"]["accuracy"], "AUC", summary["auc"], flush=True)
    importance, sample = explain_model(frame, model, sample_index=1)
    summary.update(mean_abs_shap=importance.to_dict(), sample_position=2)
    save_plot(contribution_plot(importance), folder, "contributions")
    for label in model.classes_:
        save_plot(waterfall_plot(sample, label), folder, f"waterfall_{label}")
    (folder / "metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出目录已存在，请指定新目录以保留已有结果")
    frame = read_csv(args.csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as staging:
        folder = Path(staging) / "results"
        folder.mkdir()
        run(frame, args.target, folder, args.jobs)
        folder.rename(args.output)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
