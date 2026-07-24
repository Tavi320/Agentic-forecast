from pathlib import Path

import numpy as np

from agents.critic_agent import CriticAgent
from graph.agent_graph import TimeSeriesAgentGraph
from tests.test_planner_executor import _prepared_package
from utils.analyzers import AnalyzerSuite
from utils.strategy_memory import StrategyMemory


def _candidate(plan, mae: float, baseline_mae: float):
    target = np.ones((5, 3, 4), dtype=np.float32)
    prediction = target + mae
    return {
        "status": "validation_completed",
        "model_id": plan["model_id"],
        "plan": plan,
        "best_epoch": 1,
        "epochs_ran": 1,
        "device": "cpu",
        "validation_metrics": {"mae": mae, "rmse": mae},
        "validation_baselines": {
            "persistence": {"mae": baseline_mae, "rmse": baseline_mae}
        },
        "negative_prediction_ratio": 0.0,
        "training_history": [{"epoch": 1, "train_loss": 1.0, "val_loss": 1.0}],
        "validation_prediction": prediction,
        "validation_target": target,
        "checkpoint_path": "fake.pt",
    }


def _plan(model_id="stgcn"):
    return {
        "model_id": model_id,
        "model_params": {},
        "training_params": {
            "batch_size": 4,
            "epochs": 1,
            "learning_rate": 0.001,
            "weight_decay": 0.0,
            "early_stopping_patience": 1,
            "num_workers": 0,
            "seed": 1,
        },
        "fallback_model_id": "tcn",
    }


def test_critic_accepts_candidate_that_beats_persistence():
    prepared = _prepared_package()
    report = AnalyzerSuite().run(prepared)
    plan = _plan()
    result = CriticAgent(
        config={"critic": {"use_llm": False, "min_baseline_improvement": 0.02}}
    ).run(prepared, report, plan, _candidate(plan, 0.5, 1.0), [])
    assert result["decision"] == "accept"
    assert result["accepted"] is True


def test_critic_revises_to_untried_model_when_quality_fails():
    prepared = _prepared_package()
    report = AnalyzerSuite().run(prepared)
    plan = _plan()
    result = CriticAgent(
        config={"critic": {"use_llm": False, "max_attempts": 3}}
    ).run(prepared, report, plan, _candidate(plan, 2.0, 1.0), [])
    assert result["decision"] == "revise"
    assert plan["model_id"] in result["avoid_models"]
    assert result["suggestion"]["model_id"] != plan["model_id"]


def test_strategy_memory_roundtrip_and_retrieval(tmp_path: Path):
    prepared = _prepared_package()
    report = AnalyzerSuite().run(prepared)
    plan = _plan()
    candidate = _candidate(plan, 0.5, 1.0)
    critique = {
        "decision": "accept",
        "accepted": True,
        "quality_gate": {"quality_passed": True},
    }
    path = tmp_path / "memory.json"
    memory = StrategyMemory(path)
    memory.record_success(report, plan, candidate, critique)
    memory.save()
    loaded = StrategyMemory.load(path)
    matches = loaded.retrieve(report, top_k=1, similarity_threshold=0.5)
    assert len(matches) == 1
    assert matches[0]["plan"]["model_id"] == "stgcn"


def test_graph_replans_on_quality_failure_and_tests_once(tmp_path: Path):
    config = {
        "planner": {"use_llm": False},
        "critic": {
            "enabled": True,
            "use_llm": False,
            "max_attempts": 3,
            "min_baseline_improvement": 0.02,
        },
        "report": {"use_llm": False},
        "memory": {"enabled": False},
        "models": {"available_models": ["gcn", "tcn", "stgcn"]},
        "executor": {"training": {}},
    }
    graph = TimeSeriesAgentGraph(config)

    class FakeExecutor:
        def __init__(self):
            self.models = []
            self.test_calls = 0

        def train_validate(self, prepared_data, plan, output_dir):
            del prepared_data, output_dir
            self.models.append(plan["model_id"])
            mae = 2.0 if len(self.models) == 1 else 0.5
            return _candidate(plan, mae, 1.0)

        def evaluate_test(self, prepared_data, candidate, output_dir, accepted):
            del prepared_data, output_dir
            self.test_calls += 1
            return {
                "status": "completed" if accepted else "completed_but_rejected",
                "model_id": candidate["model_id"],
                "validation_metrics": candidate["validation_metrics"],
                "test_metrics": {"mae": 0.6},
                "training_history": [],
            }

    fake = FakeExecutor()
    graph.executor_agent = fake
    state = {
        "prepared_directory": "synthetic",
        "prepared_data": _prepared_package(),
        "output_dir": str(tmp_path),
        "feedback": {},
        "candidate_results": [],
    }
    result = graph.graph.invoke(state, config={"recursion_limit": 30})
    assert len(fake.models) == 2
    assert fake.models[0] != fake.models[1]
    assert fake.test_calls == 1
    assert result["workflow_status"] == "accepted"


def test_graph_marks_rejected_after_attempt_budget_and_still_tests_once(tmp_path: Path):
    config = {
        "planner": {"use_llm": False},
        "critic": {"enabled": True, "use_llm": False, "max_attempts": 3},
        "report": {"use_llm": False},
        "memory": {"enabled": False},
        "models": {"available_models": ["gcn", "tcn", "stgcn"]},
        "executor": {"training": {}},
    }
    graph = TimeSeriesAgentGraph(config)

    class AlwaysBelowBaselineExecutor:
        def __init__(self):
            self.train_calls = 0
            self.test_calls = 0

        def train_validate(self, prepared_data, plan, output_dir):
            del prepared_data, output_dir
            self.train_calls += 1
            return _candidate(plan, 2.0 - self.train_calls * 0.2, 1.0)

        def evaluate_test(self, prepared_data, candidate, output_dir, accepted):
            del prepared_data, output_dir
            self.test_calls += 1
            assert accepted is False
            return {
                "status": "completed_but_rejected",
                "model_id": candidate["model_id"],
                "validation_metrics": candidate["validation_metrics"],
                "test_metrics": {"mae": 1.5},
                "training_history": [],
            }

    fake = AlwaysBelowBaselineExecutor()
    graph.executor_agent = fake
    state = {
        "prepared_directory": "synthetic",
        "prepared_data": _prepared_package(),
        "output_dir": str(tmp_path),
        "feedback": {},
        "candidate_results": [],
    }
    result = graph.graph.invoke(state, config={"recursion_limit": 30})
    assert fake.train_calls == 3
    assert fake.test_calls == 1
    assert result["workflow_status"] == "completed_but_rejected"


def test_graph_never_tests_candidate_that_fails_integrity_gate(tmp_path: Path):
    config = {
        "planner": {"use_llm": False},
        "critic": {"enabled": True, "use_llm": False, "max_attempts": 1},
        "report": {"use_llm": False},
        "memory": {"enabled": False},
        "models": {"available_models": ["tcn"]},
        "executor": {"training": {}},
    }
    graph = TimeSeriesAgentGraph(config)

    class InvalidExecutor:
        def __init__(self):
            self.test_calls = 0

        def train_validate(self, prepared_data, plan, output_dir):
            del prepared_data, output_dir
            candidate = _candidate(plan, 0.5, 1.0)
            candidate["best_epoch"] = 0
            return candidate

        def evaluate_test(self, prepared_data, candidate, output_dir, accepted):
            del prepared_data, candidate, output_dir, accepted
            self.test_calls += 1
            raise AssertionError("Integrity-gate failure must not reach test")

    fake = InvalidExecutor()
    graph.executor_agent = fake
    state = {
        "prepared_directory": "synthetic",
        "prepared_data": _prepared_package(),
        "output_dir": str(tmp_path),
        "feedback": {},
        "candidate_results": [],
    }
    try:
        graph.graph.invoke(state, config={"recursion_limit": 20})
    except RuntimeError as exc:
        assert "aborted before final test" in str(exc)
    else:
        raise AssertionError("Invalid candidate should abort the workflow")
    assert fake.test_calls == 0
