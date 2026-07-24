"""Validation-only quality gate plus optional LLM diagnosis for replanning."""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np
from langchain_core.messages import HumanMessage, SystemMessage

from models.registry import available_model_catalog
from utils.llm_utils import create_chat_model
from utils.strategy_memory import plan_fingerprint


logger = logging.getLogger(__name__)

CRITIC_SYSTEM_PROMPT = """
You are a spatio-temporal forecasting Critic. Diagnose why a trained candidate
failed deterministic validation quality gates and suggest one safe next plan.
You may only choose from the supplied available models and parameter ranges.
Never request test metrics or test ground truth. Return only JSON.
""".strip()


def _extract_json(content: Any) -> Dict[str, Any]:
    if isinstance(content, Mapping):
        return dict(content)
    text = str(content or "").strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            text = match.group(0)
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Critic response must be a JSON object")
    return value


def _history_summary(history: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not history:
        return {"epochs": 0}
    train = [float(item["train_loss"]) for item in history]
    val = [float(item["val_loss"]) for item in history]
    return {
        "epochs": len(history),
        "first_train_loss": train[0],
        "last_train_loss": train[-1],
        "first_val_loss": val[0],
        "last_val_loss": val[-1],
        "best_val_loss": min(val),
    }


class CriticAgent:
    """Gate validation results and create structured feedback for PlannerAgent."""

    def __init__(
        self,
        model: Optional[str] = None,
        config: Optional[dict] = None,
        llm: Any = None,
    ):
        self.config = config or {}
        self.critic_config = self.config.get("critic", {})
        self.llm = llm
        if self.llm is None and self.critic_config.get("use_llm", True):
            try:
                self.llm = create_chat_model(model=model, config=self.config)
            except Exception as exc:
                logger.warning("Critic LLM unavailable; deterministic gate remains active: %s", exc)

    def run(
        self,
        prepared_data: Mapping[str, Any],
        analyzer_report: Mapping[str, Any],
        plan: Mapping[str, Any],
        candidate: Mapping[str, Any],
        previous_candidates: Sequence[Mapping[str, Any]],
        retrieved_memory: Sequence[Mapping[str, Any]] = (),
    ) -> Dict[str, Any]:
        """Return accept/revise/select_best/abort without reading the test split."""
        attempt_number = len(previous_candidates) + 1
        maximum_attempts = max(1, int(self.critic_config.get("max_attempts", 3)))
        tried_models = {
            str(item.get("model_id") or item.get("plan", {}).get("model_id") or "")
            for item in previous_candidates
        }
        tried_models.add(str(plan.get("model_id") or ""))
        catalog = available_model_catalog(dict(prepared_data["metadata"]))
        configured = self.config.get("models", {}).get("available_models")
        if configured is not None:
            allowed = {str(model_id).lower() for model_id in configured}
            catalog = {key: value for key, value in catalog.items() if key in allowed}
        alternatives = [model_id for model_id in catalog if model_id not in tried_models]
        fallback_model = str(plan.get("fallback_model_id") or "").lower()
        if fallback_model in alternatives:
            alternatives = [fallback_model, *[m for m in alternatives if m != fallback_model]]

        if candidate.get("status") != "validation_completed":
            return self._execution_failure(
                plan,
                candidate,
                attempt_number,
                maximum_attempts,
                alternatives,
            )

        hard_errors = self._hard_gate(candidate)
        if hard_errors:
            decision = "revise" if alternatives and attempt_number < maximum_attempts else "abort"
            return {
                "decision": decision,
                "accepted": False,
                "excellent": False,
                "diagnosis_codes": hard_errors,
                "reason": "Validation result failed deterministic integrity checks.",
                "reject_plan_fingerprint": plan_fingerprint(plan),
                "avoid_models": [plan.get("model_id")],
                "suggestion": {"model_id": alternatives[0]} if decision == "revise" else {},
                "quality_gate": {"hard_gate_passed": False},
                "source": "deterministic",
            }

        metrics = candidate["validation_metrics"]
        persistence = candidate.get("validation_baselines", {}).get("persistence", {})
        candidate_mae = float(metrics["mae"])
        baseline_mae = float(persistence.get("mae", float("inf")))
        if baseline_mae == 0:
            baseline_improvement = 1.0 if candidate_mae == 0 else float("-inf")
        elif np.isfinite(baseline_mae):
            baseline_improvement = (baseline_mae - candidate_mae) / baseline_mae
        else:
            baseline_improvement = float("-inf")

        minimum_baseline = float(
            self.critic_config.get("min_baseline_improvement", 0.02)
        )
        negative_ratio = float(candidate.get("negative_prediction_ratio", 0.0))
        maximum_negative = float(
            self.critic_config.get("max_negative_prediction_ratio", 0.01)
        )
        quality_passed = (
            baseline_improvement >= minimum_baseline
            and negative_ratio <= maximum_negative
        )
        previous_maes = [
            float(item.get("validation_metrics", {}).get("mae", float("inf")))
            for item in previous_candidates
            if item.get("status") == "validation_completed"
        ]
        previous_best = min(previous_maes, default=float("inf"))
        round_improvement = (
            (previous_best - candidate_mae) / previous_best
            if np.isfinite(previous_best) and previous_best > 0
            else None
        )
        quality_gate = {
            "hard_gate_passed": True,
            "quality_passed": quality_passed,
            "candidate_val_mae": candidate_mae,
            "persistence_val_mae": baseline_mae,
            "baseline_improvement": baseline_improvement,
            "required_baseline_improvement": minimum_baseline,
            "negative_prediction_ratio": negative_ratio,
            "max_negative_prediction_ratio": maximum_negative,
            "round_improvement": round_improvement,
        }

        if quality_passed:
            memory_best = min(
                (
                    float(item.get("validation_metrics", {}).get("mae", float("inf")))
                    for item in retrieved_memory
                ),
                default=float("inf"),
            )
            excellent = candidate_mae <= memory_best if np.isfinite(memory_best) else True
            return {
                "decision": "accept",
                "accepted": True,
                "excellent": excellent,
                "diagnosis_codes": [],
                "reason": "Validation candidate beats the persistence baseline.",
                "reject_plan_fingerprint": None,
                "avoid_models": [],
                "suggestion": {},
                "quality_gate": quality_gate,
                "source": "deterministic",
            }

        diagnosis = ["WORSE_THAN_BASELINE"]
        if negative_ratio > maximum_negative:
            diagnosis.append("EXCESS_NEGATIVE_PREDICTIONS")
        if round_improvement is not None and round_improvement < float(
            self.critic_config.get("min_round_improvement", 0.01)
        ):
            diagnosis.append("NO_MEANINGFUL_ROUND_IMPROVEMENT")
        decision = (
            "revise"
            if alternatives and attempt_number < maximum_attempts
            else "select_best"
        )
        critique: Dict[str, Any] = {
            "decision": decision,
            "accepted": False,
            "excellent": False,
            "diagnosis_codes": diagnosis,
            "reason": (
                f"Validation MAE {candidate_mae:.6f} did not beat persistence MAE "
                f"{baseline_mae:.6f} by the required margin."
            ),
            "reject_plan_fingerprint": plan_fingerprint(plan),
            "avoid_models": [plan.get("model_id")],
            "suggestion": {"model_id": alternatives[0]} if decision == "revise" else {},
            "quality_gate": quality_gate,
            "source": "deterministic",
        }
        if decision == "revise" and self.llm is not None:
            try:
                llm_diagnosis = self._api_reflect(
                    analyzer_report,
                    plan,
                    candidate,
                    previous_candidates,
                    catalog,
                    alternatives,
                    quality_gate,
                    retrieved_memory,
                )
                critique = self._merge_llm_diagnosis(critique, llm_diagnosis, alternatives)
            except Exception as exc:
                logger.warning("Critic LLM diagnosis failed; deterministic directive used: %s", exc)
        return critique

    def _execution_failure(
        self,
        plan: Mapping[str, Any],
        candidate: Mapping[str, Any],
        attempt_number: int,
        maximum_attempts: int,
        alternatives: Sequence[str],
    ) -> Dict[str, Any]:
        error = str(candidate.get("error") or "Executor failed")
        fatal = any(
            marker in error
            for marker in ("requires PyTorch", "CUDA is unavailable", "MPS is unavailable")
        )
        oom = "out of memory" in error.lower()
        training = dict(plan.get("training_params", {}))
        if oom and int(training.get("batch_size", 1)) > 1 and attempt_number < maximum_attempts:
            training["batch_size"] = max(1, int(training["batch_size"]) // 2)
            decision = "revise"
            avoid_models: list[str] = []
            suggestion = {"model_id": plan.get("model_id"), "training_params": training}
            codes = ["CUDA_OOM"]
        elif not fatal and alternatives and attempt_number < maximum_attempts:
            decision = "revise"
            avoid_models = [str(plan.get("model_id"))]
            suggestion = {"model_id": alternatives[0]}
            codes = ["EXECUTION_FAILED"]
        else:
            decision = "abort"
            avoid_models = [str(plan.get("model_id"))]
            suggestion = {}
            codes = ["INFRASTRUCTURE_ERROR" if fatal else "EXECUTION_FAILED"]
        return {
            "decision": decision,
            "accepted": False,
            "excellent": False,
            "diagnosis_codes": codes,
            "reason": error,
            "reject_plan_fingerprint": plan_fingerprint(plan),
            "avoid_models": avoid_models,
            "suggestion": suggestion,
            "quality_gate": {"hard_gate_passed": False},
            "source": "deterministic",
        }

    @staticmethod
    def _hard_gate(candidate: Mapping[str, Any]) -> list[str]:
        errors = []
        prediction = np.asarray(candidate.get("validation_prediction"))
        target = np.asarray(candidate.get("validation_target"))
        if prediction.ndim != 3 or target.ndim != 3 or prediction.shape != target.shape:
            errors.append("INVALID_VALIDATION_SHAPE")
        elif not np.isfinite(prediction).all() or not np.isfinite(target).all():
            errors.append("NON_FINITE_VALIDATION_VALUES")
        metrics = candidate.get("validation_metrics", {})
        if not metrics or not all(np.isfinite(float(value)) for value in metrics.values()):
            errors.append("NON_FINITE_VALIDATION_METRICS")
        history = candidate.get("training_history", [])
        if not history or int(candidate.get("best_epoch", 0)) <= 0:
            errors.append("MODEL_NOT_TRAINED")
        elif not all(
            np.isfinite(float(item.get("train_loss", np.nan)))
            and np.isfinite(float(item.get("val_loss", np.nan)))
            for item in history
        ):
            errors.append("NON_FINITE_TRAINING_HISTORY")
        return errors

    def _api_reflect(
        self,
        analyzer_report: Mapping[str, Any],
        plan: Mapping[str, Any],
        candidate: Mapping[str, Any],
        previous_candidates: Sequence[Mapping[str, Any]],
        catalog: Mapping[str, Any],
        alternatives: Sequence[str],
        quality_gate: Mapping[str, Any],
        retrieved_memory: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        payload = {
            "task_signature": analyzer_report.get("task_signature", {}),
            "analyzer_summary": analyzer_report.get("summary", {}),
            "current_plan": dict(plan),
            "validation_metrics": candidate.get("validation_metrics", {}),
            "validation_baselines": candidate.get("validation_baselines", {}),
            "training_history_summary": _history_summary(
                candidate.get("training_history", [])
            ),
            "quality_gate": dict(quality_gate),
            "previous_attempts": [
                {
                    "model_id": item.get("model_id"),
                    "validation_metrics": item.get("validation_metrics", {}),
                    "status": item.get("status"),
                }
                for item in previous_candidates
            ],
            "retrieved_memory": [
                {
                    "plan": item.get("plan", {}),
                    "validation_metrics": item.get("validation_metrics", {}),
                    "similarity": item.get("similarity"),
                }
                for item in retrieved_memory
            ],
            "available_models": {
                model_id: catalog[model_id] for model_id in alternatives
            },
            "output_contract": {
                "diagnosis_codes": ["short_code"],
                "reason": "concise evidence-based diagnosis",
                "suggestion": {
                    "model_id": "one available model",
                    "model_params": {},
                    "training_params": {},
                },
                "confidence": "0..1",
            },
        }
        response = self.llm.invoke(
            [
                SystemMessage(content=CRITIC_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        )
        return _extract_json(getattr(response, "content", response))

    @staticmethod
    def _merge_llm_diagnosis(
        critique: Dict[str, Any],
        llm_diagnosis: Mapping[str, Any],
        alternatives: Sequence[str],
    ) -> Dict[str, Any]:
        merged = dict(critique)
        codes = llm_diagnosis.get("diagnosis_codes")
        if isinstance(codes, list):
            merged["diagnosis_codes"] = list(
                dict.fromkeys([*merged["diagnosis_codes"], *map(str, codes)])
            )
        reason = llm_diagnosis.get("reason")
        if reason:
            merged["reason"] = str(reason)
        suggestion = llm_diagnosis.get("suggestion")
        if isinstance(suggestion, Mapping) and str(suggestion.get("model_id")) in alternatives:
            merged["suggestion"] = dict(suggestion)
        try:
            merged["confidence"] = max(
                0.0, min(1.0, float(llm_diagnosis.get("confidence", 0.5)))
            )
        except (TypeError, ValueError):
            merged["confidence"] = 0.5
        merged["source"] = "deterministic+llm"
        return merged
