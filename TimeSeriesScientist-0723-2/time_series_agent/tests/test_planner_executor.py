from pathlib import Path

import numpy as np
import pytest

from agents.planner_agent import PlannerAgent
from utils.analyzers import AnalyzerSuite, reconstruct_training_signal


def _prepared_package(has_graph: bool = True):
    rng = np.random.default_rng(9)
    samples, lookback, horizon, nodes, features = 24, 12, 3, 4, 1
    base = np.sin(np.arange(samples + lookback + horizon) / 3.0)
    continuous = np.stack([base + node * 0.05 for node in range(nodes)], axis=1)
    x = np.stack([continuous[index : index + lookback] for index in range(samples)])
    y = np.stack(
        [continuous[index + lookback : index + lookback + horizon] for index in range(samples)]
    )
    x = x[..., None].astype(np.float32)
    y = y[..., None].astype(np.float32)
    target_indices = np.arange(lookback, lookback + samples, dtype=np.int64)
    adjacency = np.zeros((nodes, nodes), dtype=np.float32)
    if has_graph:
        adjacency[np.arange(nodes - 1), np.arange(1, nodes)] = 1
    splits = {}
    for name, selection in {
        "train": slice(0, 14),
        "val": slice(14, 19),
        "test": slice(19, 24),
    }.items():
        splits[name] = {
            "x": x[selection],
            "y": y[selection],
            "target_indices": target_indices[selection],
        }
    return {
        **splits,
        "graph": {
            "adjacency": adjacency,
            "edge_index": np.empty((2, 0), dtype=np.int64),
            "edge_weight": np.empty(0, dtype=np.float32),
        },
        "scaler": {
            "mean": np.zeros((1, 1, features), dtype=np.float32),
            "std": np.ones((1, 1, features), dtype=np.float32),
        },
        "metadata": {
            "dataset_name": "synthetic",
            "window_mode": "sliding",
            "normalization_mode": "canonical",
            "normalize_target": True,
            "graph_available": has_graph,
            "selected_input_indices": [0],
            "selected_target_indices": [0],
            "points_per_hour": 2,
            "missing_count": 0,
            "invalid_count_after_missing_handling": 0,
            "split_target_policy": "full_target_inside",
            "scalers": {
                "canonical": {
                    "method": "standard",
                    "scope": "global",
                    "fit_split": "train",
                }
            },
        },
    }


def test_reconstruct_training_signal_deduplicates_overlapping_windows():
    package = _prepared_package()
    signal = reconstruct_training_signal(package)
    assert signal.shape == (25, 4, 1)
    np.testing.assert_allclose(signal[:12], package["train"]["x"][0])


def test_analyzer_suite_returns_executor_task_signature():
    report = AnalyzerSuite().run(_prepared_package())
    assert report["data_quality"]["quality_passed"] is True
    assert report["task_signature"] == {
        "dataset_name": "synthetic",
        "lookback": 12,
        "horizon": 3,
        "num_nodes": 4,
        "num_features": 1,
        "target_features": 1,
        "window_mode": "sliding",
        "normalization_mode": "canonical",
        "has_graph": True,
    }


def test_planner_filters_graph_models_when_graph_is_unavailable():
    planner = PlannerAgent(config={"planner": {"use_llm": False}})
    result = planner.run(_prepared_package(has_graph=False))
    assert result["plan"]["model_id"] == "tcn"
    assert result["plan"]["fallback_model_id"] is None
    assert result["plan"]["source"] == "heuristic"


def test_planner_respects_configured_model_allowlist():
    planner = PlannerAgent(
        config={
            "planner": {"use_llm": False},
            "models": {"available_models": ["tcn"]},
        }
    )
    result = planner.run(_prepared_package(has_graph=True))
    assert result["plan"]["model_id"] == "tcn"
    assert result["plan"]["fallback_model_id"] is None


def test_planner_applies_structured_critic_feedback():
    planner = PlannerAgent(config={"planner": {"use_llm": False}})
    result = planner.run(
        _prepared_package(has_graph=True),
        feedback={
            "avoid_models": ["stgcn", "gcn"],
            "suggestion": {
                "model_id": "tcn",
                "training_params": {"batch_size": 8},
            },
        },
    )
    assert result["plan"]["model_id"] == "tcn"
    assert result["plan"]["training_params"]["batch_size"] == 8


@pytest.mark.parametrize("model_id", ["gcn", "tcn", "stgcn"])
def test_registered_model_forward_contract(model_id):
    torch = pytest.importorskip("torch")
    from models.registry import get_model_class

    parameters = {
        "lookback": 12,
        "num_features": 1,
        "horizon": 3,
        "hidden_channels": 16,
        "dropout": 0.0,
    }
    if model_id in {"tcn", "stgcn"}:
        parameters["kernel_size"] = 3
    if model_id in {"gcn", "stgcn"}:
        parameters["adjacency"] = torch.eye(4)
    model = get_model_class(model_id)(**parameters)
    assert tuple(model(torch.randn(2, 12, 4, 1)).shape) == (2, 3, 4)


def test_executor_trains_and_writes_artifacts(tmp_path: Path):
    pytest.importorskip("torch")
    from agents.executor_agent import ExecutorAgent

    package = _prepared_package(has_graph=False)
    plan = PlannerAgent(
        config={
            "planner": {"use_llm": False},
            "executor": {
                "device": "cpu",
                "training": {
                    "batch_size": 4,
                    "epochs": 2,
                    "learning_rate": 0.001,
                    "weight_decay": 0.0,
                    "early_stopping_patience": 2,
                    "num_workers": 0,
                    "seed": 7,
                },
            },
        }
    ).run(package)["plan"]
    result = ExecutorAgent(config={"executor": {"device": "cpu"}}).run(
        package, plan, output_dir=tmp_path
    )
    assert result["status"] == "completed"
    assert result["model_id"] == "tcn"
    assert result["prediction"].shape == (5, 3, 4)
    assert Path(result["checkpoint_path"]).is_file()
    assert Path(result["prediction_path"]).is_file()
