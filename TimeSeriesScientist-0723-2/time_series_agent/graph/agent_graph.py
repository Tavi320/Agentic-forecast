"""LangGraph orchestration with validation-only Critic reflection loops."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union

from langgraph.graph import END, StateGraph

from agents.critic_agent import CriticAgent
from agents.executor_agent import ExecutorAgent
from agents.planner_agent import PlannerAgent
from agents.report_agent import ReportAgent
from utils.data_utils import load_prepared_spatiotemporal_dataset
from utils.strategy_memory import StrategyMemory, compact_candidate, plan_fingerprint


logger = logging.getLogger(__name__)


class TimeSeriesAgentGraph:
    """Run analyze/retrieve -> plan/validate/critic loop -> one test -> report."""

    def __init__(
        self,
        config: Dict[str, Any],
        model: Optional[str] = None,
        debug: bool = False,
    ):
        self.config = config
        self.debug = debug
        self.planner_agent = PlannerAgent(model=model, config=config)
        self.executor_agent = ExecutorAgent(config=config)
        self.critic_agent = CriticAgent(model=model, config=config)
        self.report_agent = ReportAgent(
            model=model or config.get("llm_model"), config=config
        )
        memory_config = config.get("memory", {})
        self.strategy_memory = StrategyMemory.load(
            memory_config.get("path") if memory_config.get("enabled", True) else None
        )
        self.graph = self._build_graph()

    def _analyze_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        state["analyzer_report"] = self.planner_agent.analyze(state["prepared_data"])
        return state

    def _retrieve_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        memory_config = self.config.get("memory", {})
        if not memory_config.get("enabled", True):
            state["retrieved_memory"] = []
            return state
        state["retrieved_memory"] = self.strategy_memory.retrieve(
            state["analyzer_report"],
            top_k=int(memory_config.get("top_k", 3)),
            similarity_threshold=float(
                memory_config.get("similarity_threshold", 0.75)
            ),
        )
        return state

    def _plan_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        result = self.planner_agent.run(
            state["prepared_data"],
            feedback=state.get("feedback"),
            analyzer_report=state["analyzer_report"],
            retrieved_memory=state.get("retrieved_memory", []),
        )
        state["plan"] = result["plan"]
        state["plan_fingerprint"] = plan_fingerprint(result["plan"])
        return state

    def _execute_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        attempt = len(state.get("candidate_results", [])) + 1
        model_id = state["plan"]["model_id"]
        execution_dir = (
            Path(state["output_dir"])
            / "execution"
            / f"attempt_{attempt:02d}_{model_id}"
        )
        try:
            candidate = self.executor_agent.train_validate(
                prepared_data=state["prepared_data"],
                plan=state["plan"],
                output_dir=execution_dir,
            )
        except Exception as exc:
            logger.exception("Executor attempt %d failed for %s", attempt, model_id)
            candidate = {
                "status": "execution_failed",
                "model_id": model_id,
                "plan": dict(state["plan"]),
                "attempt": attempt,
                "error": f"{type(exc).__name__}: {exc}",
            }
        candidate["attempt"] = attempt
        candidate["plan_fingerprint"] = state["plan_fingerprint"]
        state["current_candidate"] = candidate
        return state

    def _critic_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        previous = list(state.get("candidate_results", []))
        candidate = state["current_candidate"]
        if self.config.get("critic", {}).get("enabled", True):
            critique = self.critic_agent.run(
                prepared_data=state["prepared_data"],
                analyzer_report=state["analyzer_report"],
                plan=state["plan"],
                candidate=candidate,
                previous_candidates=previous,
                retrieved_memory=state.get("retrieved_memory", []),
            )
        else:
            critique = {
                "decision": "accept",
                "accepted": True,
                "excellent": False,
                "diagnosis_codes": [],
                "reason": "Critic disabled; first valid candidate accepted.",
                "avoid_models": [],
                "suggestion": {},
                "quality_gate": {"disabled": True},
                "source": "disabled",
            }
        candidate["critique"] = critique
        state["candidate_results"] = [*previous, candidate]
        state["critic_result"] = critique
        if critique["decision"] == "revise":
            old_feedback = dict(state.get("feedback", {}))
            avoid_models = {
                str(model_id).lower()
                for model_id in old_feedback.get("avoid_models", [])
            }
            avoid_models.update(
                str(model_id).lower()
                for model_id in critique.get("avoid_models", [])
                if model_id
            )
            state["feedback"] = {
                **old_feedback,
                **critique,
                "avoid_models": sorted(avoid_models),
            }
        return state

    @staticmethod
    def _route_after_critic(state: Dict[str, Any]) -> str:
        return "revise" if state["critic_result"]["decision"] == "revise" else "finalize"

    def _finalize_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        valid = [
            candidate
            for candidate in state.get("candidate_results", [])
            if candidate.get("status") == "validation_completed"
            and (
                candidate.get("critique", {}).get("accepted", False)
                or candidate.get("critique", {})
                .get("quality_gate", {})
                .get("hard_gate_passed", False)
            )
        ]
        if not valid:
            reason = state.get("critic_result", {}).get(
                "reason", "No validation candidate completed"
            )
            raise RuntimeError(f"Workflow aborted before final test: {reason}")
        accepted = [
            candidate
            for candidate in valid
            if candidate.get("critique", {}).get("accepted", False)
        ]
        pool = accepted or valid
        selected = min(
            pool,
            key=lambda item: float(
                item.get("validation_metrics", {}).get("mae", float("inf"))
            ),
        )
        state["final_candidate"] = selected
        state["plan"] = selected["plan"]
        state["final_accepted"] = bool(accepted)
        state["workflow_status"] = (
            "accepted" if accepted else "completed_but_rejected"
        )
        state["stop_reason"] = state.get("critic_result", {}).get("reason", "")
        return state

    def _test_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        execution_dir = Path(state["output_dir"]) / "execution"
        state["execution_result"] = self.executor_agent.evaluate_test(
            prepared_data=state["prepared_data"],
            candidate=state["final_candidate"],
            output_dir=execution_dir,
            accepted=state["final_accepted"],
        )
        return state

    def _remember_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        memory_config = self.config.get("memory", {})
        if not memory_config.get("enabled", True):
            state["memory_path"] = None
            return state
        final_attempt = state["final_candidate"].get("attempt")
        final_fingerprint = state["final_candidate"].get("plan_fingerprint")
        for candidate in state.get("candidate_results", []):
            critique = candidate.get("critique", {})
            is_final = (
                candidate.get("attempt") == final_attempt
                and candidate.get("plan_fingerprint") == final_fingerprint
            )
            if is_final and critique.get("accepted"):
                self.strategy_memory.record_success(
                    state["analyzer_report"],
                    candidate["plan"],
                    candidate,
                    critique,
                )
            elif memory_config.get("write_failures", True):
                self.strategy_memory.record_failure(
                    state["analyzer_report"],
                    candidate.get("plan", state["plan"]),
                    candidate,
                    critique,
                )
        saved = self.strategy_memory.save(memory_config.get("path"))
        state["memory_path"] = str(saved) if saved else None
        return state

    def _report_node(self, state: Dict[str, Any]) -> Dict[str, Any]:
        execution = state["execution_result"]
        report_payload = {
            "prepared_directory": state["prepared_directory"],
            "workflow_status": state["workflow_status"],
            "stop_reason": state["stop_reason"],
            "analyzer_report": state["analyzer_report"],
            "retrieved_memory_count": len(state.get("retrieved_memory", [])),
            "attempts": [
                compact_candidate(candidate)
                for candidate in state.get("candidate_results", [])
            ],
            "final_plan": state["plan"],
            "final_critique": state["final_candidate"].get("critique", {}),
            "execution_result": {
                key: value
                for key, value in execution.items()
                if key not in {"prediction", "ground_truth", "training_history"}
            },
            "training_history": execution.get("training_history", []),
            "memory_path": state.get("memory_path"),
        }
        state["report"] = self.report_agent.run(report_payload)
        return state

    def _build_graph(self):
        workflow = StateGraph(dict)
        workflow.add_node("analyze", self._analyze_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("plan", self._plan_node)
        workflow.add_node("execute", self._execute_node)
        workflow.add_node("critic", self._critic_node)
        workflow.add_node("finalize", self._finalize_node)
        workflow.add_node("test", self._test_node)
        workflow.add_node("remember", self._remember_node)
        workflow.add_node("report", self._report_node)
        workflow.add_edge("analyze", "retrieve")
        workflow.add_edge("retrieve", "plan")
        workflow.add_edge("plan", "execute")
        workflow.add_edge("execute", "critic")
        workflow.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {"revise": "plan", "finalize": "finalize"},
        )
        workflow.add_edge("finalize", "test")
        workflow.add_edge("test", "remember")
        workflow.add_edge("remember", "report")
        workflow.add_edge("report", END)
        workflow.set_entry_point("analyze")
        return workflow.compile()

    def run(
        self,
        prepared_directory: Optional[Union[str, Path]] = None,
        output_dir: Optional[Union[str, Path]] = None,
        feedback: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Load one prepared package and execute the reflection workflow."""
        directory = Path(
            prepared_directory
            or self.config.get("prepared_data_dir")
            or self.config["spatiotemporal"]["output"]["directory"]
        ).expanduser()
        prepared = load_prepared_spatiotemporal_dataset(directory)
        destination = Path(
            output_dir
            or self.config.get("output_dir")
            or directory.parent / "agent_results"
        ).expanduser()
        destination.mkdir(parents=True, exist_ok=True)
        state = {
            "prepared_directory": str(directory),
            "prepared_data": prepared,
            "output_dir": str(destination),
            "feedback": feedback or {},
            "candidate_results": [],
        }
        recursion_limit = max(
            25, int(self.config.get("critic", {}).get("max_attempts", 3)) * 5 + 10
        )
        graph_config = {"recursion_limit": recursion_limit}
        if self.debug:
            final_state = state
            for update in self.graph.stream(state, config=graph_config):
                final_state = next(iter(update.values()))
            return final_state
        return self.graph.invoke(state, config=graph_config)
