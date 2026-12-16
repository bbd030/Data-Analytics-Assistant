# Data Analytics Assistant · 机器学习 Agent

第四阶段接入了本地[分类引擎](ml_engine/README.md)。上传带列名的数值特征表，指定一个离散目标列后，可以连续提问。模型通过 Chat Completions 返回 JSON 工具计划，服务端校验计划并补齐前置步骤。本地工具计算指标并绘图，中文结论直接引用计算结果。第二课时网页仍提供预览和连接测试，问答可用命令行或 HTTP 接口，完整前端留给第五阶段。

## 启动与联调

在 Python 3.13 和 PowerShell 下使用两个终端。先安装两份依赖并在第一个终端启动单进程服务。

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-ml.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8765 --no-access-log
~~~

第二个终端可先生成 60 行合成分类数据。把路径和目标列换成自己的文件即可分析其他表格，Excel 可附加 `--sheet`。如与其他服务冲突，两个命令的 `--port` 需同步调整。

~~~powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from ml_tests.test_split import example; Path('data').mkdir(exist_ok=True); example().to_csv('data/synthetic.csv',index=False,mode='x')"
.\.venv\Scripts\python.exe agent_cli.py data/synthetic.csv --target label --port 8765
~~~

命令行会单独询问受信任的服务地址、模型和密钥。可以先请求分层划分，再要求筛选特征、训练 XGBoost，最后查询准确率、混淆矩阵、ROC 或指定样本的 SHAP 贡献。留空退出。每轮的汇总、事件和图表保存在本机 `data/turn-*`，不保存模型配置。图表尤其是瀑布图可能含原始数值，请按数据权限保管。若只想离线测试，请运行下列命令。自动化测试使用模拟模型与合成数据，不能证明真实模型的选工具能力。

~~~powershell
.\.venv\Scripts\python.exe -m unittest -v test_app test_agent test_agent_cli
.\.venv\Scripts\python.exe -m unittest discover -s 第1课时 -v
.\.venv\Scripts\python.exe -m unittest discover -s ml_tests -v
~~~

## 第五阶段接口约定

所有接口仅供受信任的本机用户使用。会话和任务标识通过请求体传递，前端应将所有字段名、类别、结论和错误作为纯文本渲染。

| POST 路径 | 传入 | 返回与使用方式 |
|---|---|---|
| /api/upload、/api/sheet | 表单 file，切表加 sheet，替换时加当前 session_id | 预览、画像和新的 session_id。成功后清空前端旧结果并丢弃旧会话的迟到响应。不传旧标识会创建独立会话。 |
| /api/ask | JSON，见下例 | 默认等待完成。长任务用 background=true，返回 HTTP 202 和 job_id。 |
| /api/progress | JSON，含 session_id、job_id | 建议每秒查询一次。status 依次为 queued、running、done 或 error。含 elapsed_ms 和截至当前的完整 events，终态含 code，成功时有 results 和 answer，失败时有 message。仅保留最新一轮任务。 |
| /api/artifact | JSON，含 session_id、artifact_id | 返回 PNG 或 PDF 二进制。标识在 results 对应步骤的 artifacts 数组中，name 为文件名。等待本轮结束再下载。 |

下例仅展示请求结构。config 与 /api/test 一致，每轮从当前配置传入，不把密钥放在 URL 或日志中。

~~~json
{
  "session_id": "<上传响应中的随机值>",
  "question": "按标签分层划分，筛选特征、训练模型并输出分类报告和 ROC 曲线",
  "target": "label",
  "config": {"base_url": "https://example.org/v1", "model": "<模型名>", "api_key": "<运行时提供>"},
  "parameters": {"seed": 42, "test_size": 0.2, "folds": 5},
  "background": true
}
~~~

- **选择和校验**。模型只收到按顺序抽取的任务词、部分数值选项、是否已指定目标、已完成工具名和当前划分参数。不会把原始问题、文件名、列名列表、单元格、图表或会话标识作为上下文外发。词表可能遗漏新说法，遇到歧义应使用明确的任务名称和结构化参数。模型只能返回 tools 和可选的 seed、test_size、folds。拒绝多余字段、重复或未知工具及越界参数，不执行生成代码。
- **工具依赖**。inspect → split → rfecv → train。report 和 roc、shap 依赖 train，confusion 依赖 report。单特征直接保留。模型若选择末端工具，系统会计算尚缺的前置步骤，可能启动完整训练。events 中 planning、plan、started、completed、reused、failed 分别记录规划、已校验参数、开始、完成、缓存复用和失败。进度按实际阶段与耗时报告，不估算拟合百分比。
- **参数继承**。首次分类请用 target 指定目标列，或在问句中写“目标列为「label」”。后续可省略。显式参数优先，未指定的条件沿用上轮。seed 为 0 到 4294967295 的整数，test_size 为 0.1 到 0.5，folds 为 2 到 10。默认按第三阶段的 48 组网格、5 折负对数损失调参，每次搜索串行执行。可在 parameters.grid 中为 n_estimators、max_depth、learning_rate 三项分别提供课程网格的非空子集。其他网格不受支持。
- **复用与清理**。改变目标、划分、折数或网格会清空原计算结果及图表。样本位置 sample_position 从 1 开始，默认第 2 条，仅改变位置时保留模型并更新 SHAP。classes[i] 对应编码 i，混淆矩阵行是真实类别、列是预测类别。重复记录可能跨集合，split.overlap_rows 统计测试集中与训练集完全相同的记录条数，不能据此证明独立个体上的泛化能力。
- **失败和并发**。同步分析失败从 detail 读取，后台失败读取终态 message。404 表示标识已失效，409 表示本会话忙，422 表示输入、计划或计算不满足要求，502 表示模型服务出错，503 表示队列已满。两个后台线程最多接收 8 个运行和排队任务。同一会话同时只允许一轮。切表使旧标识立即失效，已经进入的计算步骤可能运行到结束，其结果不会回写新会话。内存会话最多 16 个，容量不足时淘汰最久未使用的空闲会话，空闲超过一小时后在下次访问时清理。重启服务会清空会话。

## 在本机使用

服务运行时打开 [医表助手](http://127.0.0.1:8765/)。如果重启电脑后打不开，双击“启动医表助手.cmd”，保持窗口开启，再访问该地址。已运行时不需要重复启动。手动启动的服务可在对应窗口按 Ctrl+C 停止。

页面默认载入合成工作簿。切换“门诊记录”和“每日汇总”可核对数据范围。点击“上传表格”可选择同目录的“合成评分示例.csv”。点击“字段详情”查看列名、推断类型和缺失数。数值统计按整张当前表计算，页面最多显示四位小数。

上传和切表均在本机处理。切表会重新提交同一文件给本机服务，刷新后恢复合成示例。单个文件暂限 25 MiB，XLSX 解压后暂限 150 MiB。CSV 按逗号分隔，依次尝试 UTF-8 和 GB18030。默认第一行为列名，空单元格算缺失。导入时自动推断类型，数字形式的编号可能丢失前导零。正式数据需另核对编号、缺失编码和单位。不要把数字编号的统计摘要当作分析结论。

## 验证真实模型

在右上角打开“模型配置”，依次输入以下三项，再点“保存并测试连接”。

- base_url 是提供 Chat Completions 接口的服务地址。如服务商给出带 /v1 的地址，请保留该路径。外部地址必须使用 HTTPS。
- model 是服务商提供的模型标识。
- api_key 是访问密钥。只在可信服务上使用。默认仅保存地址和模型名称，勾选记住密钥后才在浏览器本地明文保存。更改地址会清空输入框中的旧密钥。共享电脑请勿勾选。截图时隐藏密钥。

连接测试发送固定问题“请只回复：连接成功”，不附带表格。命令行在项目目录运行以下命令，按提示填写同一组参数。输入密钥时终端不显示字符。

~~~powershell
.\.venv\Scripts\python.exe model_check.py
~~~

真实服务的网页和命令行都取得有效回复后，才可记录真实模型连通性通过。不要把密钥写进报告。

## 2026-12-15 第二课时历史验收记录

| 检查 | 实测结果 |
|---|---|
| 浏览器加载合成 XLSX | 门诊记录 8 行 4 列，预览前 5 行，年龄缺失 1 项。完整表有效年龄 7 项，均值 32 岁。 |
| 浏览器切换工作表 | 每日汇总 3 行 2 列，接诊量 28、34、31，均值 31。字段详情随表更新。 |
| 浏览器上传第二份合成 CSV | 6 行 3 列，前 5 行可见。全表有效评分 0、12、6、10、2，均值 6。 |
| 网页连接测试 | 仅在本机模拟服务验证，收到“模拟回复”。刷新后保留地址和模型名，默认不保存密钥。已清除测试配置。 |
| 自动化测试 | test_app.py 13 项通过，覆盖上传、切表、空表、编码、错误配置、超时、模拟命令行等。第 1 课时提示词 5 项通过。 |
| 待验证 | 正式数据、真实模型网页与命令行连接、有效旧版 XLS 样本。 |

表中记录仅对应第二课时。第四阶段使用受控分类工具与轮询，未引入任意代码执行、自动纠错或 SSE。自动化测试与课程正式评测分开记录。
