# Planner / Executor / GPU 工作流修改说明

> 历史说明：本文记录上一阶段 Planner/Executor 基础改造。线性 Graph、Executor fallback 和一次性 val/test 接口已经由后续 Critic 反思循环取代；当前实现请以 `CriticAgent_反思循环与策略记忆修改说明_20260723.md` 为准。

日期：2026-07-23

## 1. 最终架构

```text
Python preprocessing
        ↓
PlannerAgent
  ├─ AnalyzerSuite（确定性分析）
  └─ LLM/规则（生成受约束方案）
        ↓
ExecutorAgent（GCN / TCN / STGCN）
        ↓
ReportAgent
```

预处理不再属于 Agent，也不调用 LLM。旧 `analysis + validation` 职责合并为 Planner；旧 `forecast` 职责由 Executor 承担。

## 2. 逐文件、函数和类说明

### `time_series_agent/main.py`

- `parse_args()`：只暴露信号、图、输出目录、窗口、步幅、覆盖和分析开关。理由：入口只负责确定性预处理，不混入 Agent 参数。
- `main()`：深拷贝时空配置后直接调用 `prepare_spatiotemporal_dataset()`。理由：彻底去掉 PreprocessAgent，保证预处理无需 API。

### `time_series_agent/run_workflow.py`（新增）

- `parse_args()`：新增 prepared/output、GPU device、epoch、batch size、learning rate、worker、LLM 与 debug 参数。理由：GPU 服务器可直接用命令行运行完整流程。
- `_build_config()`：合并 CLI 覆盖，`--no-llm` 同时关闭 Planner 和 Report 的 LLM。理由：支持无 API 的可复现训练。
- `main()`：执行 LangGraph，保存 `report.md` 与 `workflow_summary.json`。理由：CLI 不返回大数组到终端，只输出可追踪的摘要与路径。

### `time_series_agent/check_llm.py`（新增）

- `main()`：解析实际 provider/model/base URL，用短超时发送最小请求，且不打印 key。理由：训练前单独定位 API、模型名和地址问题。

### `time_series_agent/config/default_config.py`

- `LLM_CONFIG`：仅保留代码实际支持的 `zhipu`、`openai` 两类 Chat Completions provider。理由：删掉无法由 `llm_utils` 创建的 Google/Anthropic 假配置。
- `SPATIOTEMPORAL_CONFIG`：集中定义 PEMS08、清洗、图、严格时间切分、sliding 窗口和 train-only scaler。
- `MODEL_CONFIG`：模型白名单为 GCN/TCN/STGCN；Planner 现在真正执行该白名单。
- `PLANNER_CONFIG`、`REPORT_CONFIG`：分别控制两处 LLM 调用。
- `EXECUTOR_CONFIG`：集中定义 device 与训练参数。
- `DEFAULT_CONFIG`：只组合当前流程实际读取的键。理由：删除旧切片实验、可视化、传统模型、未执行 timeout/retry 等冗余配置。

### `time_series_agent/graph/agent_graph.py`

- `TimeSeriesAgentGraph.__init__()`：只初始化 Planner、Executor、Report。
- `_plan_node()`：保存 Analyzer 报告与单模型方案。
- `_execute_node()`：执行主方案；模型级失败时按 `fallback_model_id` 用注册表默认参数重试一次；PyTorch 缺失或 CUDA/MPS 不可用时直接报环境错误。理由：让 Planner 输出的 fallback 真正生效，同时避免环境错误重复训练。
- `_report_node()`：过滤预测大数组后交给 Report，降低 LLM payload。
- `_build_graph()`：固定为 `plan -> execute -> report -> END`。
- `run()`：加载一个 prepared 包，创建结果目录并执行完整图。

### `time_series_agent/agents/planner_agent.py`（新增）

- `_extract_json()`：从 LLM 文本或 fenced JSON 中提取对象。
- `_nearest_allowed()`：把 LLM 参数限制到注册表允许值。
- `PlannerAgent.__init__()`：初始化 AnalyzerSuite；API 不可用时自动使用规则规划。
- `run()`：分析 prepared 数据，校验质量，按数据契约及 `MODEL_CONFIG` 过滤模型，再生成规范方案。
- `_run_llm()`：只发送压缩的 Analyzer 结果、模型目录和输出契约，不发送原始数据。
- `_heuristic_plan()`：根据时序/空间结构在 TCN、GCN、STGCN 中确定性选择主/备模型。
- `_normalize_plan()`：校验模型 ID、参数、训练边界、confidence 和 fallback，生成 Executor 固定接口。

### `time_series_agent/utils/analyzers.py`（新增）

- `_safe_correlation()`、`_autocorrelation()`：提供数值稳定的相关性计算。
- `_ks_statistic()`、`_population_stability_index()`：检测训练区间内分布漂移；SciPy 不可用时 KS 有本地算法兜底。
- `reconstruct_training_signal()`：去重重叠窗口，只用训练窗口重建有序信号，避免 val/test 信息泄漏。
- `_target_position()`：确认单目标特征与输入特征契约。
- `DataQualityAnalyzer.run()`：检查形状、有限值、sliding/canonical、train-only scaler。
- `TemporalAnalyzer.run()`：计算趋势、波动、小时/日/周季节相关性和可选 ADF。
- `_connected_components()`、`_morans_i()`：为图结构和空间依赖分析提供基础统计。
- `SpatialAnalyzer.run()`：输出边数、密度、连通分量、边相关性和 Moran's I。
- `DistributionRiskAnalyzer.run()`：按节点计算 KS、PSI、标准化均值漂移。
- `ResourceAnalyzer.run()`：报告 CPU、内存、Torch 与 CUDA 可用性，不启动训练。
- `AnalyzerSuite.run()`：按稳定顺序运行所有 Analyzer，并生成 Planner 使用的 task signature 与摘要。

### `time_series_agent/agents/executor_agent.py`（新增）

- `ExecutorAgent.run()`：按方案创建 DataLoader、模型、Adam 与 MSE，训练/早停、恢复最佳权重、反归一化、评估并保存 checkpoint/prediction/JSON；新增逐 epoch 日志。
- `_validate_contract()`：拒绝不兼容的窗口、归一化、目标数、模型 ID 和任意参数。
- `_resolve_device()`：`auto` 按 CUDA→MPS→CPU 选择；显式 `cuda` 不可用时快速失败。
- `_set_seed()`：设置 Python、NumPy、Torch/CUDA 随机种子。
- `_normalized_adjacency()`：构造带自环的对称归一化邻接矩阵。
- `_make_loader()`：把 `[S,L,N,F] / [S,H,N,1]` 转为训练张量。
- `_train_epoch()`、`_loss()`、`_predict()`：拆分训练、验证与推理，确保 test 只在最终评估使用。
- `_inverse_target()`：按 prepared scaler 恢复目标尺度。
- `_metrics()`：计算 MAE、RMSE、MAPE。

### `time_series_agent/models/registry.py`（新增）

- `MODEL_CATALOG`：唯一可信模型池，保存 class path、兼容条件、默认/允许参数。
- `get_model_class()`：只允许加载注册类，阻止 Planner 注入任意 import path。
- `available_model_catalog()`：按窗口模式和图可用性过滤；无图时只开放 TCN。

### `time_series_agent/models/gcn.py`（新增）

- `GraphConvolution`：执行预归一化邻接矩阵的一阶图卷积。
- `GCNForecaster`：把 lookback×feature 展平为节点特征，经两层图卷积输出 `[B,H,N]`。

### `time_series_agent/models/tcn.py`（新增）

- `TemporalBlock`：因果扩张卷积、残差、激活与 dropout。
- `TCNForecaster`：节点共享时间卷积参数，不依赖图，输出 `[B,H,N]`。

### `time_series_agent/models/stgcn.py`（新增）

- `GatedTemporalConv`：节点维不卷积的因果门控时间卷积。
- `STGCNForecaster`：时间卷积→图传播→时间卷积，输出 `[B,H,N]`。

### `time_series_agent/agents/report_agent.py`

- `convert_to_json_serializable()`：只保留当前 payload 需要的 NumPy/容器转换，去掉旧 pandas 类型依赖。
- `get_report_prompt()`：把已过滤的实验摘要转换为报告提示。
- `ReportAgent.__init__()`：支持 `report.use_llm=false`，API 初始化失败时不阻断训练。
- `run()`：调用 LLM 并对限流重试；禁用/失败则使用本地报告。
- `_generate_fallback_report()`：基于实际模型与指标输出本地 Markdown，不再错误地把所有 fallback 都描述成限流。

### `time_series_agent/utils/data_utils.py`

- 数据类 `RawSpatioTemporalData`、`GraphData`、`WindowData`、`ASTGCNWindowData`、`DatasetSplits`、`ScalerState`：固定各阶段数据契约。
- `_json_safe()`、`_atomic_savez()`、`_atomic_json()`：安全序列化并以临时文件原子落盘。
- `DataLoader`：`load_signal_npz/load_edge_csv/load_raw_dataset` 校验原始 `[T,N,F]` 和图；`load_prepared_*` 读取 prepared 包。
- `DataPreprocessor`：形状、特征选择、缺失/非法值、scaler、邻接矩阵和图归一化均为确定性 Python 实现。
- `DataSplitter`：计算时间边界，创建 sliding/ASTGCN 窗口，并按 target time 做严格 train/val/test 切分和保存。
- `DataValidator`：覆盖原始信号、特征、边、邻接矩阵、窗口、切分和 scaler 契约。
- `DataAnalyzer`：生成基础统计、缺失模式、时间模式、趋势、ADF 与空间依赖；仅服务预处理产物，不参与 Agent 决策。
- `ASTGCNDataAdapter.transform_split()`：保留预处理兼容能力；当前 Executor 明确只接收 sliding。
- `_deep_merge()`、`_require_valid()`、`_replace_targets()`、`_fit_legacy_scalers()`：配置合并、失败检查和兼容分支辅助函数。
- `prepare_spatiotemporal_dataset()`：完整纯 Python 预处理入口。
- `load_prepared_spatiotemporal_dataset()`：Planner/Executor 共享的 prepared 加载入口。

### `time_series_agent/utils/llm_utils.py`（新增）

- `_first_env()`：按 provider 读取第一个有效环境变量。
- `resolve_llm_settings()`：解析 provider/model/key/base URL/超时，错误信息指出应设置的变量且不泄露 key。
- `create_chat_model()`：创建统一 `ChatOpenAI` 客户端，兼容智谱及 OpenAI-compatible Chat Completions。

### 测试文件

- `tests/test_spatiotemporal_data_utils.py`：覆盖滑窗、边界切分、归一化与 prepared 落盘/加载。
- `tests/test_llm_utils.py`：覆盖智谱/OpenAI 环境变量、模型覆盖、缺 key 与不支持 provider。
- `tests/test_planner_executor.py`：覆盖 Analyzer、无图过滤、模型白名单、fallback、三模型前向与 Executor 产物。

### `requirements.txt`

- 只保留 NumPy、SciPy、Statsmodels、psutil、PyTorch、LangChain/LangGraph/OpenAI 和 pytest。
- 删除旧传统模型、TensorFlow/Keras、boosting、绘图和格式化依赖。理由：当前活动代码无引用，减少 GPU 服务器安装冲突和时间。

### `README.md`

- 删除创建环境要求，改为 GPU 服务器现有 Python 的安装、CUDA 验证、API 配置、预处理、完整运行、后台运行和故障处理命令。

## 3. 删除内容及理由

### 旧 Agent

- `agents/preprocess_agent.py`：预处理改为纯 Python。
- `agents/analysis_agent.py`、`agents/validation_agent.py`：职责由 Planner 的 Analyzer + 方案生成取代。
- `agents/forecast_agent.py`：职责由 Executor 取代。
- `agents/memory.py`：新状态由 LangGraph state 与落盘产物承担，活动代码无引用。

### 旧工具

- `utils/model_library.py`：旧单变量传统模型库，与注册的 GCN/TCN/STGCN 模型池冲突且无引用。
- `utils/visualization_utils.py`：旧报告绘图链未被新工作流调用。
- `utils/file_utils.py`：旧目录/缓存管理器未被新工作流调用。
- `requirements.local.txt`：与 requirements 重复且包含大量旧依赖。
- 全部 `__pycache__/*.pyc`：旧模块编译缓存，防止打包后被误认为仍可导入。

## 4. 接口契约

Planner 输出的 `plan` 至少包含：

```json
{
  "model_id": "stgcn",
  "model_params": {},
  "training_params": {},
  "validation": {"primary_metric": "mae"},
  "fallback_model_id": "gcn",
  "reason": "...",
  "confidence": 0.7,
  "source": "heuristic"
}
```

Executor 输入为 prepared 包和该 plan；输出包含 `model_id`、训练配置、device、最佳 epoch、validation/test metrics、checkpoint/prediction/summary 路径和训练历史。

## 5. 本机检查结果

- 19 个 Python 文件 AST 解析通过（清理时点；新增测试后总数会相应增加但语法再次检查）。
- `tests/test_llm_utils.py`：5/5 通过。
- 真实 PEMS08 prepared 包成功加载：train `10690×12×170×1`，图可用。
- 真实数据 Analyzer + 无 LLM Planner 成功：主模型 STGCN，fallback GCN。
- `run_workflow.py --help` 和 `main.py --help` 正常。
- 本机没有 PyTorch，因此没有在本机伪装完成训练；三模型前向和完整 Executor 训练需在目标 GPU 服务器执行 `pytest` 或正式命令。
