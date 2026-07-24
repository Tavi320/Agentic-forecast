"""Active configuration for preprocessing, planning, and GPU execution."""

from __future__ import annotations

import os
from pathlib import Path


WORKSPACE_ROOT = Path(__file__).resolve().parents[3]
PEMS08_DIRECTORY = WORKSPACE_ROOT / "pems08"

# Both providers use the OpenAI-compatible Chat Completions protocol.
LLM_CONFIG = {
    "openai": {
        "provider": "openai",
        "model": "gpt-4o",
        "temperature": 0.1,
        "max_tokens": 4000,
        "api_base": "https://api.openai.com/v1",
    },
    "zhipu": {
        "provider": "zhipu",
        "model": "glm-4.7-flash",
        "temperature": 0.1,
        "max_tokens": 4000,
        "api_base": "https://open.bigmodel.cn/api/paas/v4",
    },
}

DEFAULT_LLM_PROVIDER = os.getenv("LLM_PROVIDER", "zhipu").lower()
if DEFAULT_LLM_PROVIDER not in LLM_CONFIG:
    DEFAULT_LLM_PROVIDER = "zhipu"
DEFAULT_LLM_MODEL = os.getenv(
    "LLM_MODEL", LLM_CONFIG[DEFAULT_LLM_PROVIDER]["model"]
)

SPATIOTEMPORAL_CONFIG = {
    "dataset": {
        "name": "PEMS08",
        "signal_path": str(PEMS08_DIRECTORY / "pems08.npz"),
        "signal_key": "data",
        "graph_path": str(PEMS08_DIRECTORY / "distance.csv"),
        "num_nodes": 170,
        "raw_num_features": 3,
        "points_per_hour": 12,
        "frequency_minutes": 5,
    },
    "features": {
        "input_indices": [0],
        "target_indices": [0],
        "input_names": ["flow"],
        "target_names": ["flow"],
    },
    "cleaning": {
        "missing_strategy": "temporal_interpolate",
        "null_value": None,
        "missing_fallback": "zero",
        "min_value": 0.0,
        "max_value": None,
        "invalid_strategy": "temporal_interpolate",
    },
    "graph": {
        "required": False,
        "from_column": "from",
        "to_column": "to",
        "weight_column": "cost",
        "adjacency_mode": "gaussian",
        "sigma": 328.1,
        "threshold": None,
        "directed": True,
        "add_self_loop": False,
        "normalization": "none",
    },
    "split": {
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "test_ratio": 0.2,
        "basis": "target_time",
        "target_policy": "full_target_inside",
    },
    "window": {
        "mode": "sliding",
        "input_length": 12,
        "horizon": 12,
        "stride": 1,
    },
    "normalization": {
        "mode": "canonical",
        "method": "standard",
        "scope": "global",
        "eps": 1e-6,
        "normalize_target": True,
    },
    "analysis": {
        "enabled": True,
        "stationarity_mode": "aggregate",
        "max_sample_nodes": 20,
        "top_k": 10,
    },
    "output": {
        "directory": str(PEMS08_DIRECTORY / "processed" / "PEMS08"),
        "save_analysis": True,
        "overwrite": False,
    },
}

MODEL_CONFIG = {
    "available_models": ["gcn", "tcn", "stgcn"],
    "selection_mode": "single_model",
}

PLANNER_CONFIG = {"use_llm": True}

REPORT_CONFIG = {"use_llm": True}

CRITIC_CONFIG = {
    "enabled": True,
    "use_llm": True,
    "max_attempts": 3,
    "min_baseline_improvement": 0.02,
    "min_round_improvement": 0.01,
    "max_negative_prediction_ratio": 0.01,
}

MEMORY_CONFIG = {
    "enabled": True,
    "path": str(PEMS08_DIRECTORY / "agent_results" / "strategy_memory.json"),
    "top_k": 3,
    "similarity_threshold": 0.75,
    "write_failures": True,
}

EXECUTOR_CONFIG = {
    "device": "auto",
    "output_dir": str(PEMS08_DIRECTORY / "agent_results" / "execution"),
    "training": {
        "batch_size": 32,
        "epochs": 100,
        "learning_rate": 0.001,
        "weight_decay": 0.0001,
        "early_stopping_patience": 10,
        "num_workers": 0,
        "seed": 42,
    },
}

DEFAULT_CONFIG = {
    "prepared_data_dir": SPATIOTEMPORAL_CONFIG["output"]["directory"],
    "output_dir": str(PEMS08_DIRECTORY / "agent_results"),
    "llm_provider": DEFAULT_LLM_PROVIDER,
    "llm_model": DEFAULT_LLM_MODEL,
    "llm_temperature": 0.1,
    "llm_max_tokens": 4000,
    "llm_timeout": 120,
    "llm_max_retries": 2,
    "spatiotemporal": SPATIOTEMPORAL_CONFIG,
    "models": MODEL_CONFIG,
    "planner": PLANNER_CONFIG,
    "critic": CRITIC_CONFIG,
    "memory": MEMORY_CONFIG,
    "report": REPORT_CONFIG,
    "executor": EXECUTOR_CONFIG,
}
