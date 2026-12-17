"""Local classification tools and Chinese conclusions derived from their outputs."""
from ml_engine.inspection import inspect_dataset
from ml_engine.preprocessing import prepare_dataset
from ml_engine.selection import select_features, selection_plot
from ml_engine.training import train_xgboost
from ml_engine.evaluation import evaluate_model, confusion_plot
from ml_engine.roc import roc_plot


def execute(state, tool, figures):
    df, target, params = state.frame, state.target, state.params
    if tool == "inspect":
        if not target:
            return {"rows": len(df), "columns": list(df), "missing": df.isna().sum().to_dict()}
        return inspect_dataset(df, target)
    if tool == "split":
        state.split = prepare_dataset(df, target, seed=params.seed, test_size=params.test_size)
        data = state.split
        overlap = df.loc[data.test.index].merge(df.loc[data.train.index].drop_duplicates())
        return {"classes": data.classes, "train_rows": len(data.train), "test_rows": len(data.test),
                "overlap_rows": len(overlap), "seed": data.seed, "test_size": params.test_size}
    if tool == "rfecv":
        if state.split.train.shape[1] == 1:
            return {"selected": list(state.split.train), "cv_accuracy": [], "artifacts": []}
        selector = select_features(state.split, folds=params.folds)
        return {"selected": selector.get_feature_names_out().tolist(),
                "cv_accuracy": selector.cv_results_["mean_test_score"].tolist(),
                "artifacts": figures(state, {"rfecv": lambda: selection_plot(selector)})}
    if tool == "train":
        selected = state.results["rfecv"]["selected"]
        search = train_xgboost(state.split, selected, grid=params.grid, folds=params.folds, jobs=1)
        state.model = search.best_estimator_
        return {"best_params": search.best_params_, "best_neg_log_loss": float(search.best_score_),
                "candidates": len(search.cv_results_["params"]), "folds": params.folds,
                "objective": state.model.objective, "features": selected}
    if tool == "report":
        return evaluate_model(state.split, state.model)
    if tool == "confusion":
        report = state.results["report"]
        return {"matrix": report["matrix"], "classes": report["classes"],
                "artifacts": figures(state, {"confusion": lambda: confusion_plot(report)})}
    if tool == "roc":
        scores = {}

        def draw_roc():
            auc, fig = roc_plot(state.split, state.model)
            scores.update(auc)
            return fig
        plots = figures(state, {"roc": draw_roc})
        return {"auc": scores, "classes": state.split.classes, "artifacts": plots}
    if tool == "shap":
        from ml_engine.explanation import explain_model, contribution_plot, waterfall_plot
        importance, sample = explain_model(df, state.model, sample_index=state.sample_position - 1)
        plots = {"contributions": lambda: contribution_plot(importance)}
        for label in state.model.classes_:
            plots[f"waterfall_{label}"] = lambda i=label: waterfall_plot(sample, i)
        return {"mean_abs_shap": importance.to_dict(), "sample_position": state.sample_position,
                "leading_feature": importance.sum(axis=1).idxmax(), "artifacts": figures(state, plots)}
    raise ValueError("不支持的操作")


def describe(tool, result):
    if tool == "inspect":
        count = len(result["missing"])
        return f"当前表共 {result['rows']} 条记录、{count} 列，缺失 {sum(result['missing'].values())} 个单元格。"
    if tool == "split":
        return (f"按标签分层划分，训练集 {result['train_rows']} 条，测试集 {result['test_rows']} 条。"
                f"测试集中与训练集完全相同的记录有 {result['overlap_rows']} 条。")
    if tool == "rfecv":
        if not result["cv_accuracy"]:
            return "只有一个输入特征，直接保留，未执行 RFECV。"
        return (f"RFECV 在训练集选出 {len(result['selected'])} 个特征，"
                f"交叉验证平均准确率为 {max(result['cv_accuracy']):.2%}。")
    if tool == "train":
        best = result["best_params"]
        return (f"XGBoost 在训练集用 {result['folds']} 折交叉验证比较了 {result['candidates']} 组参数，"
                f"最优组合为 {best['n_estimators']} 棵树、最大深度 {best['max_depth']}、"
                f"学习率 {best['learning_rate']}。")
    if tool == "report":
        report = result["report"]
        recalls = [report[str(i)]["recall"] for i in range(len(result["classes"]))]
        lowest = min(recalls)
        codes = "、".join(str(i) for i, recall in enumerate(recalls) if recall == lowest)
        return (f"测试集 {sum(map(sum, result['matrix']))} 条记录，准确率 {report['accuracy']:.2%}。"
                f"编码类别 {codes} 召回率最低，为 {lowest:.2%}。")
    if tool == "confusion":
        count, actual, predicted = max((n, i, j) for i, row in enumerate(result["matrix"])
                                       for j, n in enumerate(row) if i != j)
        if not count:
            return "测试集混淆矩阵中没有误判记录。"
        return f"按误判条数统计，真实编码 {actual} 被判为 {predicted} 的记录最多，共 {count} 条。"
    if tool == "roc":
        scores = result["auc"]
        details = "、".join(f"编码 {k} 为 {v:.4f}" for k, v in scores.items() if k != "macro")
        return f"测试集各类 AUC 中，{details}。插值后宏平均 ROC 的 AUC 为 {scores['macro']:.4f}。"
    if tool == "shap":
        return (f"全表各类平均绝对 SHAP 值之和最高的特征为「{result['leading_feature']}」。"
                f"瀑布图解释原表第 {result['sample_position']} 条记录的模型原始分数，不能据此推断因果。")
