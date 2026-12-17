# 表格分类引擎

这个模块可以单独运行，也可以由后端按步骤调用。命令行读取带列名的 UTF-8 CSV，目标列由调用方指定。输入特征需要为有限数值，标签需要为二分类或多分类。数据检查会报告重复行和相同特征对应多个标签的情况，保留原始行序。缺失值和非数值特征需要先处理。

命令行和网页都将 CSV 空单元格视为缺失，保留 `NA` 等文本标签。标签类型混杂时，检查结果会附上类型以区分同名标签，分类前请统一标签类型。只有一个特征时直接保留，跳过 RFECV，不生成对应图件，`cv_accuracy` 为空列表。

## 本地运行

在仓库根目录使用 Python 3.13 创建虚拟环境。下面的命令以 Windows PowerShell 为例，路径可替换成本机数据文件。每次运行使用新的输出目录。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-ml.txt
.\.venv\Scripts\python.exe -m unittest discover -s ml_tests -v
.\.venv\Scripts\python.exe -m ml_engine "data/input.csv" --target fetal_health --output data/run-01
```

输出目录位于 Git 忽略的 data 下。metrics.json 记录输入检查、原始类别顺序、入选特征、交叉验证得分、最优参数、分类报告、混淆矩阵、AUC 和平均绝对 SHAP 值。每张图同时提供 PNG 和 PDF。瀑布图针对原表第二条记录，每个编码类别一张。图表可能包含数据值，请按数据使用范围保管。

## 与 Agent 对接

| 模块 | 调用与状态 |
| --- | --- |
| inspection | inspect_dataset(frame, target) 返回数据质量和类别频数。 |
| preprocessing | prepare_dataset(frame, target) 生成 Split，包含训练集、测试集、编码标签及原始类别列表。编码 i 对应 classes[i]。 |
| selection | select_features(split) 仅用训练集拟合 RFECV。通过 get_feature_names_out() 获取有序列名。 |
| training | train_xgboost(split, columns) 返回 GridSearchCV。保存其 best_estimator_ 供后续任务复用。 |
| evaluation、roc | evaluate_model(split, model) 与 roc_plot(split, model) 在同一测试集上评测。宏平均使用各类 FPR 并集插值，先平均 TPR 再积分。 |
| explanation | explain_model(frame, model) 按模型列序解释全表，返回全局贡献和单条样本的解释。贡献单位为模型原始分数。 |

后端应按会话保存同一次运行的输入表、Split、选中列和拟合模型。更换数据或目标列后清空旧状态。训练为同步 CPU 任务，建议在独立进程中执行。图表用完后关闭对应 Figure。

## 复现约定

按标签分层进行 8∶2 划分，随机种子 42。随机森林 RFECV 逐次移除一个特征，使用五折分层交叉验证的准确率选优。XGBoost 搜索 48 组参数，按五折负对数损失选优，再使用留出集进行一次评价。默认并发 2，可通过 --jobs 1 串行运行。最优特征数由当前输入和实际交叉验证得分决定。

切分单位是记录。若存在重复行或同一受试者的多次记录，训练集和测试集可能共享信息。评估独立受试者上的泛化能力需要可靠的分组标识和单独设计的验证方案。
