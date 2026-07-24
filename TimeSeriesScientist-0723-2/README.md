# TimeSeriesScientist：Planner / Executor 时空预测工作流

当前版本只保留一条活动流程：

```text
原始 NPZ/CSV
    ↓
Python 确定性预处理（无 Agent、无 LLM）
    ↓
PlannerAgent（Analyzer 分析 + 可选 LLM 生成单模型方案）
    ↓
ExecutorAgent（只训练并评估 validation）
    ↓
CriticAgent（质量门控 + 可选 LLM 诊断）
    ├── 不通过：结构化反馈 → Planner 重选并循环
    └── 通过/耗尽：选择 validation 最优模型
    ↓
ExecutorAgent（最终模型只评估一次 test）
    ↓
StrategyMemory（普通工具类，保存成功策略/失败记录）
    ↓
ReportAgent（API 可用时生成 LLM 报告，否则生成本地报告）
```

Planner 只能从注册模型池 `GCN / TCN / STGCN` 中选择，不能生成任意代码或导入路径。Executor 当前接收 `sliding + canonical + 单目标特征` 的 prepared 数据。

## 目录

```text
time_series_agent/
├── agents/
│   ├── planner_agent.py       # Analyzer + LLM/规则规划
│   ├── critic_agent.py        # validation 质量门控 + LLM 诊断
│   ├── executor_agent.py      # train/validation 与最终 test 分离
│   └── report_agent.py        # LLM/本地兜底报告
├── config/default_config.py
├── graph/agent_graph.py       # plan -> validate -> critic 循环
├── models/
│   ├── gcn.py
│   ├── tcn.py
│   ├── stgcn.py
│   └── registry.py
├── utils/
│   ├── analyzers.py
│   ├── data_utils.py
│   ├── llm_utils.py
│   └── strategy_memory.py     # 非 Agent 策略记忆
├── main.py                    # 仅预处理
├── run_workflow.py            # 完整工作流 CLI
├── check_llm.py               # API 连通性检查
└── requirements.txt
```

## GPU 服务器运行

下面不创建新的 conda/venv，直接使用 GPU 服务器已有的 Python 环境。当前 PyTorch 要求 Python 3.9 或更高；CUDA 版 PyTorch 应按服务器驱动选择，安装命令以 [PyTorch 官方安装选择器](https://pytorch.org/get-started/locally/) 为准。

### 1. 安装依赖

```bash
cd /path/to/time_series_agent

python3 --version
nvidia-smi

# 如果服务器尚未安装 CUDA 版 PyTorch，先执行官方选择器生成的 pip 命令。
# 然后安装项目依赖；已满足 torch>=2.0 时不会重复安装。
python3 -m pip install -r requirements.txt
```

确认 PyTorch 能看到 GPU：

```bash
python3 -c "import torch; print('torch=', torch.__version__); print('cuda=', torch.cuda.is_available()); print('device=', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

`cuda=False` 时先处理显卡驱动/PyTorch CUDA 构建问题，不要启动 Executor。

### 2. 设置 LLM API

API 只给 Planner、Critic 和 Report 使用；预处理与模型训练不会把数据交给 LLM。Critic 只接收压缩的 validation 指标与训练摘要，不接收 test 数据。

智谱（默认）：

```bash
export LLM_PROVIDER="zhipu"
export ZAI_API_KEY="你的智谱API_KEY"
export LLM_MODEL="glm-4.7-flash"

# 仅在使用自定义地址时设置
# export ZAI_API_BASE="https://open.bigmodel.cn/api/paas/v4"
```

OpenAI 或兼容 Chat Completions 的中转地址：

```bash
export LLM_PROVIDER="openai"
export OPENAI_API_KEY="你的API_KEY"
export LLM_MODEL="你的模型名"

# OpenAI 官方地址；使用中转服务时换成其完整 /v1 前缀
export OPENAI_API_BASE="https://api.openai.com/v1"
```

检查 API：

```bash
python3 check_llm.py
```

本项目使用 OpenAI-compatible Chat Completions 协议。只支持 Responses API、但不支持 `/chat/completions` 的接口不能直接使用。不要把 key 写进代码或提交到压缩包。

### 3. 准备数据

如果已经有 prepared 目录，可直接跳到下一步。否则执行纯 Python 预处理：

```bash
DATA_DIR="$(realpath ../../pems08)"

python3 main.py \
  --signal "$DATA_DIR/pems08.npz" \
  --graph "$DATA_DIR/distance.csv" \
  --output "$DATA_DIR/processed/PEMS08" \
  --window-mode sliding \
  --stride 1 \
  --overwrite
```

预处理目录中应包含 train/val/test、graph、scaler 和 metadata 等文件。Executor 不接收 `astgcn` 窗口，因此完整工作流请使用 `sliding`。

### 4. 在 GPU 上跑完整流程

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

指定显卡：

```bash
CUDA_VISIBLE_DEVICES=0 python3 run_workflow.py \
  --prepared "$DATA_DIR/processed/PEMS08" \
  --output "$DATA_DIR/agent_results" \
  --device cuda
```

无需 API 的完整训练：

```bash
python3 run_workflow.py \
  --prepared "$DATA_DIR/processed/PEMS08" \
  --output "$DATA_DIR/agent_results" \
  --device cuda \
  --no-llm
```

`--no-llm` 只关闭 Planner/Critic/Report 的 API，Critic 的确定性质量门和重选循环仍然工作。完全不读写长期记忆时增加 `--no-memory`。

后台运行示例：

```bash
nohup python3 run_workflow.py \
  --prepared "$DATA_DIR/processed/PEMS08" \
  --output "$DATA_DIR/agent_results" \
  --device cuda \
  --epochs 100 \
  --batch-size 32 \
  > workflow.log 2>&1 &
```

查看日志：

```bash
tail -f workflow.log
```

## 输出

```text
agent_results/
├── execution/
│   ├── attempt_01_<model>/
│   │   ├── <model>_best.pt
│   │   ├── <model>_candidate.json
│   │   └── <model>_validation_predictions.npz
│   ├── attempt_02_<model>/...
│   ├── <model>_predictions.npz
│   └── <model>_execution.json
├── strategy_memory.json
├── report.md
└── workflow_summary.json
```

`workflow_summary.json` 记录每轮方案、validation 指标、持久性基线、Critic 结论、最终方案、test 指标和停止原因。循环内不读取 test；test 只对最终 validation 候选执行一次。没有候选超过基线时仍保留 validation 最优模型，但状态标记为 `completed_but_rejected`，不会写入成功记忆。

## 常见问题

- CUDA OOM：Critic 会把 batch size 减半重试一次；仍失败时再手动减小 `--batch-size`。
- API 不可用：先执行 `python3 check_llm.py`；也可用 `--no-llm`，Planner 使用规则，Critic 保留确定性门控，Report 使用本地模板。
- GPU 时间：`--max-attempts 3` 最多训练三个候选，不等于只训练一次；调试时可先用 `--epochs 2 --max-attempts 2`。
- prepared 目录已存在：只有重新预处理时才需要 `--overwrite`；运行 `run_workflow.py` 不需要。
- 图缺失：Planner 只开放 TCN；GCN/STGCN 必须有有效邻接图。
- 想限制模型池：在 `config/default_config.py` 的 `MODEL_CONFIG["available_models"]` 中保留允许使用的模型。

## 测试

```bash
python3 -m pytest -q tests
```

模型前向与 Executor 训练测试需要 PyTorch；GPU 正确安装后会自动执行。
