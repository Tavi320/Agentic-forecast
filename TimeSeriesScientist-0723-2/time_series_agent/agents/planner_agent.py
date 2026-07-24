"""Analyze a prepared dataset and produce one safe model execution plan."""

from __future__ import annotations

import json
import logging
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

from langchain_core.messages import HumanMessage, SystemMessage

from models.registry import available_model_catalog
from utils.analyzers import AnalyzerSuite
from utils.data_utils import load_prepared_spatiotemporal_dataset
from utils.llm_utils import create_chat_model


logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """
You are a spatio-temporal forecasting Planner. Select exactly one model from
the supplied model catalog and provide safe model and training parameters.
Never invent a model, import path, checkpoint path, shell command, or Python
code. Prefer TCN for predominantly temporal structure, GCN for predominantly
spatial structure, and STGCN when both temporal and spatial structure are
strong. Return only one JSON object matching the requested contract.
""".strip()


DEFAULT_TRAINING_PARAMS: Dict[str, Any] = {
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 10,
    "num_workers": 0,
    "seed": 42,
}

TRAINING_LIMITS = {
    "batch_size": (1, 512),
    "epochs": (1, 1000),
    "learning_rate": (1e-6, 1.0),
    "weight_decay": (0.0, 1.0),
    "early_stopping_patience": (1, 100),
    "num_workers": (0, 32),
    "seed": (0, 2**31 - 1),
}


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
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Planner response must be a JSON object")
    return payload


def _nearest_allowed(value: Any, allowed: list[Any], default: Any) -> Any:
    if value in allowed:
        return value
    if isinstance(default, (int, float)) and isinstance(value, (int, float)):
        return min(allowed, key=lambda candidate: abs(float(candidate) - float(value)))
    return default


class PlannerAgent:
    """Combine deterministic analyzers with constrained LLM model planning."""

    def __init__(
        self,
        model: Optional[str] = None,
        config: Optional[dict] = None,
        analyzers: Optional[AnalyzerSuite] = None,
        llm: Any = None,
    ):
        self.config = config or {}
        self.planner_config = self.config.get("planner", {})
        self.analyzers = analyzers or AnalyzerSuite()
        self.llm = llm
        if self.llm is None and self.planner_config.get("use_llm", True):
            try:
                self.llm = create_chat_model(model=model, config=self.config)
            except Exception as exc:
                logger.warning("Planner LLM unavailable; using heuristic plan: %s", exc)

    ##入口
    def run(
        self,
        prepared_data: Union[str, Path, Mapping[str, Any]],
        feedback: Optional[Mapping[str, Any]] = None,
        analyzer_report: Optional[Mapping[str, Any]] = None,
        retrieved_memory: Optional[list[Mapping[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Return ``analyzer_report`` and an executor-ready single-model plan."""
        prepared = (
            load_prepared_spatiotemporal_dataset(prepared_data)
            if isinstance(prepared_data, (str, Path))
            else dict(prepared_data)
        )
        analyzer_report = dict(analyzer_report or self.analyzers.run(prepared))
        if not analyzer_report["summary"]["data_quality_passed"]:
            raise ValueError(
                "Prepared data failed planner quality checks: "
                f"{analyzer_report['data_quality']['errors']}"
            )
        catalog = available_model_catalog(prepared["metadata"])
        configured_models = self.config.get("models", {}).get("available_models")
        if configured_models is not None:
            allowed = {str(model_id).lower() for model_id in configured_models}
            catalog = {
                model_id: specification
                for model_id, specification in catalog.items()
                if model_id in allowed
            }
        feedback = feedback or {}
        avoid_models = {str(model).lower() for model in feedback.get("avoid_models", [])}
        avoid_model = str(feedback.get("avoid_model") or "").lower()
        if avoid_model:
            avoid_models.add(avoid_model)
        for model_id in avoid_models:
            catalog.pop(model_id, None)
        if not catalog:
            raise ValueError("No registered model satisfies the prepared data contract")

        raw_plan = None
        plan = None
        if self.llm is not None:
            try:
                raw_plan = self._run_llm(
                    analyzer_report,
                    catalog,
                    feedback,
                    retrieved_memory or [],
                )
                raw_plan = self._apply_feedback(raw_plan, feedback, catalog)
                plan = self._normalize_plan(raw_plan, catalog, "llm")
            except Exception as exc:
                logger.warning("LLM planning failed; using heuristic plan: %s", exc)
        if plan is None:
            raw_plan = self._heuristic_plan(
                analyzer_report,
                catalog,
                feedback,
                retrieved_memory or [],
            )
            raw_plan = self._apply_feedback(raw_plan, feedback, catalog)
            plan = self._normalize_plan(raw_plan, catalog, "heuristic")
        return {"analyzer_report": analyzer_report, "plan": plan}

    def analyze(
        self, prepared_data: Union[str, Path, Mapping[str, Any]]
    ) -> Dict[str, Any]:
        """Run deterministic analyzers once before any reflection loop."""
        prepared = (
            load_prepared_spatiotemporal_dataset(prepared_data)
            if isinstance(prepared_data, (str, Path))
            else dict(prepared_data)
        )
        report = self.analyzers.run(prepared)
        if not report["summary"]["data_quality_passed"]:
            raise ValueError(
                "Prepared data failed planner quality checks: "
                f"{report['data_quality']['errors']}"
            )
        return report

    def _run_llm(
        self,
        analyzer_report: Mapping[str, Any],
        catalog: Mapping[str, Any],
        feedback: Mapping[str, Any],
        retrieved_memory: list[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        payload = {
            "task_signature": analyzer_report["task_signature"],
            "summary": analyzer_report["summary"],
            "temporal": analyzer_report["temporal"],
            "spatial": analyzer_report["spatial"],
            "distribution_risk": analyzer_report["distribution_risk"],
            "resource": analyzer_report["resource"],
            "available_models": catalog,
            "feedback": dict(feedback),
            "retrieved_strategy_memory": [
                {
                    "plan": item.get("plan", {}),
                    "validation_metrics": item.get("validation_metrics", {}),
                    "baseline_metrics": item.get("baseline_metrics", {}),
                    "similarity": item.get("similarity"),
                }
                for item in retrieved_memory
            ],
            "output_contract": {
                "model_id": "one key from available_models",
                "model_params": "allowed values from the selected model",
                "training_params": DEFAULT_TRAINING_PARAMS,
                "fallback_model_id": "another available model or null",
                "reason": "concise evidence-based reason",
                "confidence": "number from 0 to 1",
            },
        }
        response = self.llm.invoke(
            [
                SystemMessage(content=PLANNER_SYSTEM_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
            ]
        )
        return _extract_json(getattr(response, "content", response))

    @staticmethod
    def _heuristic_plan(
        analyzer_report: Mapping[str, Any],
        catalog: Mapping[str, Any],
        feedback: Mapping[str, Any],
        retrieved_memory: list[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        summary = analyzer_report["summary"]
        temporal = summary["has_temporal_structure"]
        spatial = summary["has_spatial_structure"]
        structural_preference = (
            ["stgcn", "gcn", "tcn"]
            if temporal and spatial
            else ["gcn", "stgcn", "tcn"]
            if spatial
            else ["tcn", "stgcn", "gcn"]
        )
        suggested = str(feedback.get("suggestion", {}).get("model_id") or "").lower()
        memory_models = [
            str(item.get("plan", {}).get("model_id") or "").lower()
            for item in retrieved_memory
        ]
        preferred = list(
            dict.fromkeys(
                [
                    *([suggested] if suggested else []),
                    *memory_models,
                    *structural_preference,
                ]
            )
        )
        model_id = next(model for model in preferred if model in catalog)
        fallback = next((model for model in preferred if model in catalog and model != model_id), None)
        reasons = {
            "tcn": "Temporal structure dominates or no usable graph is available.",
            "gcn": "The graph and spatial dependency are strong enough for graph convolution.",
            "stgcn": "Both temporal and spatial dependencies are strong.",
        }
        return {
            "model_id": model_id,
            "model_params": catalog[model_id]["default_params"],
            "training_params": {},
            "fallback_model_id": fallback,
            "reason": reasons[model_id],
            "confidence": 0.7,
        }

    @staticmethod
    def _apply_feedback(
        raw_plan: Mapping[str, Any],
        feedback: Mapping[str, Any],
        catalog: Mapping[str, Any],
    ) -> Dict[str, Any]:
        """Apply Critic directives before the normal safety clamp."""
        result = deepcopy(dict(raw_plan))
        suggestion = feedback.get("suggestion", {})
        if not isinstance(suggestion, Mapping):
            return result
        suggested_model = str(suggestion.get("model_id") or "").lower()
        if suggested_model in catalog:
            result["model_id"] = suggested_model
            result["model_params"] = dict(suggestion.get("model_params", {}))
        suggested_training = suggestion.get("training_params")
        if isinstance(suggested_training, Mapping):
            result["training_params"] = {
                **dict(result.get("training_params", {})),
                **dict(suggested_training),
            }
        return result

    def _normalize_plan(
        self,
        raw_plan: Mapping[str, Any],
        catalog: Mapping[str, Any],
        source: str,
    ) -> Dict[str, Any]:
        model_id = str(raw_plan.get("model_id") or "").lower()
        if model_id not in catalog:
            raise ValueError(f"Planner selected unavailable model: {model_id!r}")
        specification = catalog[model_id]
        supplied_model_params = raw_plan.get("model_params", {})
        if not isinstance(supplied_model_params, Mapping):
            supplied_model_params = {}
        model_params = deepcopy(specification["default_params"])
        for name, allowed in specification["allowed_params"].items():
            if name in supplied_model_params:
                model_params[name] = _nearest_allowed(
                    supplied_model_params[name], allowed, model_params[name]
                )

        configured_training = {
            **DEFAULT_TRAINING_PARAMS,
            **self.config.get("executor", {}).get("training", {}),
        }
        hard_max_epochs = self.config.get("executor", {}).get("max_epochs")
        if hard_max_epochs is not None:
            hard_max_epochs = int(hard_max_epochs)
            if hard_max_epochs < 1:
                raise ValueError("executor.max_epochs must be at least 1")
        supplied_training = raw_plan.get("training_params", {})
        if not isinstance(supplied_training, Mapping):
            supplied_training = {}
        training_params: Dict[str, Any] = {}
        integer_fields = {
            "batch_size",
            "epochs",
            "early_stopping_patience",
            "num_workers",
            "seed",
        }
        for name, default in configured_training.items():
            if name not in TRAINING_LIMITS:
                continue
            low, high = TRAINING_LIMITS[name]
            if name == "epochs" and hard_max_epochs is not None:
                high = min(high, hard_max_epochs)
            value = supplied_training.get(name, default)
            value = int(value) if name in integer_fields else float(value)
            training_params[name] = max(low, min(high, value))

        fallback = raw_plan.get("fallback_model_id")
        fallback = str(fallback).lower() if fallback else None
        if fallback not in catalog or fallback == model_id:
            fallback = next((name for name in catalog if name != model_id), None)
        confidence = max(0.0, min(1.0, float(raw_plan.get("confidence", 0.5))))
        return {
            "schema_version": "1.0",
            "model_id": model_id,
            "model_params": model_params,
            "training_params": training_params,
            "validation": {"primary_metric": "mae", "save_best_checkpoint": True},
            "fallback_model_id": fallback,
            "reason": str(raw_plan.get("reason") or "Planner selected the model."),
            "confidence": confidence,
            "source": source,
        }
