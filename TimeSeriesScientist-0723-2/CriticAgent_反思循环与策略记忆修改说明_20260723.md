# CriticAgent 反思循环与策略记忆修改说明

日期：2026-07-23

## 一、目标与边界

本轮在现有 `PlannerAgent → ExecutorAgent → ReportAgent` 框架中加入：

```text
Analyzer/Memory → Planner → Train+Validation → Critic
                         ↑                    │
                         └──── revise ────────┘
Critic → Finalize → Test once → Memory write → Report
```

- `CriticAgent` 是 Agent，内部包含确定性质量门控和可选 LLM 诊断。
- 策略记忆不是 Agent，只是 `utils/strategy_memory.py` 中的普通数据工具类。
- 预处理继续使用纯 Python，不增加 PreprocessAgent，也不调用 LLM。
- 反思循环只使用 validation；test 只在最终方案选定后执行一次。
- 设计借鉴 CastFlow 的 reflection loop 与 strategy memory，但没有直接复制其面向单序列工具调度的实现。

## 二、逐文件、函数和类说明

### 1. `time_series_agent/agents/critic_agent.py`（新增）

#### `_extract_json()`

从 LLM 返回的纯 JSON、Markdown JSON fence 或普通文本中提取对象。原因：Critic 必须接收结构化 directive，不能依赖自由文本控制循环。

#### `_history_summary()`

把完整训练历史压缩为首轮、末轮、最佳 validation loss 和 epoch 数。原因：减少发给 LLM 的 token，且不发送模型权重或原始数组。

#### `CriticAgent.__init__()`

读取 `critic` 配置并按需创建 LLM。API/key 不可用时只关闭 LLM 诊断，确定性门仍然可用。

#### `CriticAgent.run()`

核心反思入口：

1. 只接收 validation candidate，不读取 test split。
2. 过滤当前 prepared 数据可执行的模型。
3. 识别已尝试模型，优先使用 Planner 提供的 `fallback_model_id`。
4. 执行完整性硬门。
5. 比较模型 validation MAE 与 persistence validation MAE。
6. 达标返回 `accept`；未达标且还有预算返回 `revise`；预算耗尽返回 `select_best`。
7. 仅在需要 revise 时可选调用 LLM 生成诊断与下一方案建议。

#### `_execution_failure()`

将执行异常转为结构化 Critic 结论：

- PyTorch/CUDA/MPS 环境错误：`abort`。
- CUDA OOM：batch size 减半，允许同模型重试一次。
- 普通模型执行失败：拒绝当前模型并重选未尝试模型。

#### `_hard_gate()`

确定性检查：validation prediction/target 必须同为 `[S,H,N]`、全部有限，指标有限，训练历史存在且有限，`best_epoch > 0`。

#### `_api_reflect()`

只向 LLM 发送：task signature、Analyzer 摘要、当前 plan、validation 指标/基线、训练摘要、历史候选和相似记忆。明确不发送 test metrics、test ground truth 或大数组。

#### `_merge_llm_diagnosis()`

只接受可用模型目录内的 LLM suggestion；LLM 不能把确定性 FAIL 改成 PASS，也不能生成任意模型/import path。

### 2. `time_series_agent/utils/strategy_memory.py`（新增，非 Agent）

#### `_json_safe()`

把 NumPy 标量/数组和容器转换为 JSON 可保存对象。

#### `plan_fingerprint()`

对 `model_id + model_params + training_params` 生成稳定 SHA-256 短指纹，用于识别完全相同的训练方案。

#### `_task_signature()`、`_compatible()`

提取任务签名，并在检索前硬过滤 window mode、normalization、目标特征数和图可用性，防止不兼容记忆迁移。

#### `_feature_vector()`、`_similarity()`

用 lookback/horizon/节点数/特征数、季节性、趋势、图密度、边相关性、Moran's I 和漂移比例构造实验级向量。原因：CastFlow 的单序列均值/采样点 embedding 不适合 `[T,N,F]` 图时空任务。

#### `compact_candidate()`

移除 prediction/ground truth 等大数组，并压缩 training history，供 workflow summary、Report 和 Memory 使用。

#### `StrategyMemory.load()`

从 versioned JSON 加载成功策略和失败记录；文件不存在时返回空记忆，支持冷启动。

#### `StrategyMemory.retrieve()`

先做任务兼容过滤，再按相似度和 validation MAE 排序，返回 top-k 成功策略。相同数据集增加小幅优先级，但不会越过兼容门。

#### `StrategyMemory.record_success()`

仅保存 Critic accepted 的最终候选，包括任务签名、Analyzer 摘要、plan、validation 指标、基线、质量门结果和训练摘要。相同任务+方案只保留 validation MAE 更好的记录。

#### `StrategyMemory.record_failure()`

失败记录单独保存 model、方案指纹、validation 指标、诊断代码和错误，不会作为成功策略推荐给 Planner。

#### `StrategyMemory.save()`

使用同目录临时文件再原子替换，避免进程中断写坏 memory JSON；失败记录保留最近1000条。

### 3. `time_series_agent/agents/executor_agent.py`（重构）

#### `train_validate()`（新增主循环接口）

- 只创建 train/validation DataLoader，完全不创建 test loader。
- 训练、early stopping、恢复最佳权重。
- 保存 candidate checkpoint、validation predictions 和完整 training history。
- 计算 validation 模型指标和 persistence baseline。
- 返回 `validation_completed` candidate，供 Critic 判断。

#### `evaluate_test()`（新增最终接口）

- 只加载 Critic/Finalize 选定的 checkpoint。
- 对 test 执行一次推理。
- 保存最终 predictions 和 execution JSON。
- accepted 候选标记 `completed`；没有候选超过基线但选择 validation 最优时标记 `completed_but_rejected`。

#### `run()`

保留旧的一次性接口兼容性，内部调用 `train_validate()` 后再调用 `evaluate_test()`；LangGraph 循环不使用该兼容入口。

#### `_torch_components()`、`_load_prepared()`

集中延迟导入 PyTorch及 prepared 加载，保持无 Torch 机器可以完成静态和 Planner/Critic 检查。

#### `_validate_contract()`

增加 `required_splits`，循环训练只验证 train/val，最终评估只验证 test；同时确认单目标包含在输入特征中。

#### `_build_model()`

统一从注册模型池构造模型并注入邻接矩阵。

#### `_persistence_prediction()`

使用每个 validation 窗口最后一个已知目标值生成 `[S,H,N]` 持久性预测，作为质量门最低基线。

#### `_metrics()`

保留 MAE/RMSE，MAPE 改为忽略近零真值的 masked MAPE，并新增 WAPE、SMAPE、R²。原因：原始 PEMS08 中零值会让 MAPE 达到千万级，不能用于 Critic。

其他 `_resolve_device()`、`_set_seed()`、`_normalized_adjacency()`、`_make_loader()`、`_train_epoch()`、`_loss()`、`_predict()`、`_inverse_target()` 继续承担设备、训练、推理和反归一化职责。

### 4. `time_series_agent/agents/planner_agent.py`

#### `PlannerAgent.analyze()`（新增）

在循环前只运行一次 AnalyzerSuite，避免每次重选重复分析同一 prepared 数据。

#### `PlannerAgent.run()`

新增 `analyzer_report` 和 `retrieved_memory` 参数；支持 `avoid_models`、Critic suggestion 和相似成功策略。

#### `_run_llm()`

Planner prompt 新增压缩后的 strategy memory 和 Critic feedback。

#### `_heuristic_plan()`

无 LLM 时按顺序考虑：Critic suggestion → 相似成功记忆 → 数据结构启发式；被 Critic 拒绝的模型已从 catalog 删除。

#### `_apply_feedback()`（新增）

把 Critic 的建议模型、模型参数和训练参数合并到 raw plan，再交给原有 `_normalize_plan()` 做白名单和数值边界限制。

### 5. `time_series_agent/graph/agent_graph.py`（重构）

#### `TimeSeriesAgentGraph.__init__()`

初始化 PlannerAgent、ExecutorAgent、CriticAgent、ReportAgent 和普通 StrategyMemory。

#### `_analyze_node()`、`_retrieve_node()`

循环前运行一次 Analyzer，并检索兼容的成功策略。

#### `_plan_node()`

把 Analyzer、Memory 和上一轮 Critic feedback 交给 Planner，同时生成方案指纹。

#### `_execute_node()`

每轮调用 `train_validate()`，产物写入独立的 `attempt_XX_<model>`，不会覆盖前一轮；异常转为 candidate 交给 Critic。

#### `_critic_node()`

调用 CriticAgent、保存每轮 critique、累计 `avoid_models` 和 suggestion。

#### `_route_after_critic()`

`revise` 返回 Planner；`accept/select_best/abort` 进入 Finalize。

#### `_finalize_node()`

优先从 accepted candidates 选择 validation MAE 最小者；无 accepted 时从所有有效候选选择 validation 最优，并标记 `completed_but_rejected`；没有任何有效 candidate 时终止。

#### `_test_node()`

最终唯一调用 `evaluate_test()` 的节点。

#### `_remember_node()`

accepted 最终候选写入成功记忆，其余尝试按配置写入失败记录。记忆工具不是 LangGraph Agent。

#### `_report_node()`

向 Report 传递压缩后的多轮候选、最终 Critic 结论、停止原因、最终 validation/test 指标和 memory 路径。

#### `_build_graph()`

由原线性 `plan → execute → report` 改为条件循环：

```text
analyze → retrieve → plan → execute → critic
                         ↑               │
                         └── revise ─────┘
critic → finalize → test → remember → report
```

#### `run()`

初始化 `candidate_results`，按 `max_attempts` 配置足够的 LangGraph recursion limit。

### 6. `time_series_agent/config/default_config.py`

新增 `CRITIC_CONFIG`：

- `enabled`
- `use_llm`
- `max_attempts=3`
- `min_baseline_improvement=0.02`
- `min_round_improvement=0.01`
- `max_negative_prediction_ratio=0.01`

新增 `MEMORY_CONFIG`：

- `enabled`
- `path`
- `top_k=3`
- `similarity_threshold=0.75`
- `write_failures`

### 7. `time_series_agent/run_workflow.py`

#### `parse_args()`

新增：

- `--max-attempts`
- `--min-baseline-improvement`
- `--memory-path`
- `--no-memory`

#### `_build_config()`

`--no-llm` 现在同时关闭 Planner、Critic、Report 的 API，但不关闭 Critic 确定性门；指定 output 时默认把 memory 写到 output 下。

#### `main()`

`workflow_summary.json` 新增 workflow status、stop reason、所有压缩候选、最终 critique 和 memory path。

### 8. `time_series_agent/agents/report_agent.py`

- LLM 报告 prompt 明确包含 Critic decision，而不是旧 ensemble 描述。
- 本地 fallback 报告新增 workflow status、尝试次数、persistence baseline、Critic accepted/reason。
- 主要展示 WAPE，避免把含零值的原始 MAPE 当作核心判断。

### 9. 测试

#### `tests/test_planner_executor.py`

- 删除旧异常 fallback 专用测试，因为异常和质量失败现在统一由 Critic 循环处理。
- 新增 Planner 结构化 Critic feedback 测试。
- 保留 Analyzer、模型池、三模型 forward 和真实 Executor artifact 测试。

#### `tests/test_critic_memory.py`（新增）

- candidate 超过 persistence 时 Critic accept。
- candidate 低于质量门时 Critic revise 到未尝试模型。
- StrategyMemory 保存、加载和检索 roundtrip。
- 使用 FakeExecutor 验证质量失败后重选，且最终 test 调用次数严格为1。

### 10. `README.md`

更新架构、GPU 命令、Critic/Memory 参数、attempt 输出目录、状态含义、无 LLM/无 Memory 行为和 GPU 成本提示。

## 三、关键接口

Critic 输出：

```json
{
  "decision": "accept | revise | select_best | abort",
  "accepted": false,
  "excellent": false,
  "diagnosis_codes": ["WORSE_THAN_BASELINE"],
  "reason": "...",
  "reject_plan_fingerprint": "...",
  "avoid_models": ["stgcn"],
  "suggestion": {
    "model_id": "tcn",
    "training_params": {}
  },
  "quality_gate": {
    "candidate_val_mae": 48.0,
    "persistence_val_mae": 25.0,
    "baseline_improvement": -0.92
  },
  "source": "deterministic+llm"
}
```

## 四、输出目录变化

```text
agent_results/
├── execution/
│   ├── attempt_01_stgcn/
│   │   ├── stgcn_best.pt
│   │   ├── stgcn_candidate.json
│   │   └── stgcn_validation_predictions.npz
│   ├── attempt_02_tcn/...
│   ├── <final_model>_predictions.npz
│   └── <final_model>_execution.json
├── strategy_memory.json
├── workflow_summary.json
└── report.md
```

## 五、运行示例

```bash
DATA_DIR="$(realpath ../../pems08)"

python3 run_workflow.py \
  --prepared "$DATA_DIR/processed/PEMS08" \
  --output "$DATA_DIR/agent_results" \
  --device cuda \
  --epochs 100 \
  --batch-size 32 \
  --num-workers 4 \
  --max-attempts 3 \
  --min-baseline-improvement 0.02
```

无 LLM 但保留确定性 Critic：

```bash
python3 run_workflow.py \
  --prepared "$DATA_DIR/processed/PEMS08" \
  --output "$DATA_DIR/agent_results" \
  --device cuda \
  --no-llm
```

## 六、CastFlow 来源说明

设计参考：

- `Forever-Pan/CastFlow/workflow/engine.py` 的 reflection loop。
- `Forever-Pan/CastFlow/forecasting/modules.py` 的 deterministic + API reflection 分层。
- `Forever-Pan/CastFlow/workflow/memory.py` 的成功轨迹记忆思想。

CastFlow 使用 MIT License。本实现针对图时空模型训练重新设计了 validation 门、实验任务签名和记忆结构；若后续复制 CastFlow 实质代码，应继续保留其版权和许可声明。

## 七、验证结果

本地已完成的验证：

- 22 个 Python 源文件全部通过 AST 语法解析。
- `tests/test_llm_utils.py` 共 5 个测试通过。
- 直接执行 Critic/记忆/反思循环的 6 个测试函数，全部通过；覆盖首轮拒绝后重选、最多尝试次数、最终 test 只调用一次、全部不达标时标记 rejected，以及完整性硬门失败时绝不进入 test。
- 直接执行 Analyzer/Planner 的 5 个测试函数，全部通过。
- 直接执行预处理的 9 个测试函数，全部通过。
- 成功加载现有 PEMS08 prepared 数据：训练集窗口形状为 `[10690, 12, 170, 1]`，图数据可用；无 LLM Planner 能输出合法注册模型方案。
- `main.py --help` 和 `run_workflow.py --help` 均可正常运行。
- 已检查 Python 代码，没有残留对旧 `analysis_agent` / `validation_agent` / `forecast_agent` / `preprocess_agent` 的导入。

本机环境没有安装 `pytest` 和 PyTorch，因此未在本机进行真实模型训练、CUDA 前向和完整 `pytest` 命令验证。这部分需在 GPU 服务器安装项目依赖后执行：

```bash
python3 -m pytest -q tests

python3 run_workflow.py \
  --prepared "$DATA_DIR/processed/PEMS08" \
  --output "$DATA_DIR/agent_results" \
  --device cuda \
  --epochs 2 \
  --max-attempts 2 \
  --no-llm
```

上述短跑通过后，再将 `--epochs` 调整为正式训练轮数并开启 API。
