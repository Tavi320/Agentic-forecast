"""Non-agent experiment strategy memory for Planner retrieval and loop history."""

from __future__ import annotations

import hashlib
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def plan_fingerprint(plan: Mapping[str, Any]) -> str:
    """Return a stable fingerprint for the executable part of one plan."""
    payload = {
        "model_id": plan.get("model_id"),
        "model_params": plan.get("model_params", {}),
        "training_params": plan.get("training_params", {}),
    }
    encoded = json.dumps(_json_safe(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def _task_signature(analyzer_report: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(analyzer_report.get("task_signature", {}))


def _compatible(left: Mapping[str, Any], right: Mapping[str, Any]) -> bool:
    for key in ("window_mode", "normalization_mode", "target_features", "has_graph"):
        if left.get(key) != right.get(key):
            return False
    return True


def _feature_vector(analyzer_report: Mapping[str, Any]) -> np.ndarray:
    task = analyzer_report.get("task_signature", {})
    temporal = analyzer_report.get("temporal", {})
    spatial = analyzer_report.get("spatial", {})
    drift = analyzer_report.get("distribution_risk", {})
    aggregate = temporal.get("aggregate", {})
    values = [
        math.log1p(float(task.get("lookback", 0))),
        math.log1p(float(task.get("horizon", 0))),
        math.log1p(float(task.get("num_nodes", 0))),
        math.log1p(float(task.get("num_features", 0))),
        float(temporal.get("strongest_seasonality", 0.0)),
        float(aggregate.get("trend_strength", 0.0)),
        float(spatial.get("graph_density", 0.0)),
        float(spatial.get("mean_edge_abs_correlation", 0.0)),
        float(spatial.get("mean_morans_i", 0.0)),
        float(drift.get("drift_node_ratio", 0.0)),
    ]
    vector = np.nan_to_num(np.asarray(values, dtype=np.float32))
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else vector


def _similarity(left: np.ndarray, right: np.ndarray) -> float:
    if left.shape != right.shape:
        return 0.0
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.dot(left, right) / denominator) if denominator > 0 else 0.0


def compact_candidate(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    """Remove arrays while retaining enough evidence for memory and reports."""
    excluded = {
        "validation_prediction",
        "validation_target",
        "prediction",
        "ground_truth",
        "training_history",
    }
    compact = {
        key: _json_safe(value)
        for key, value in candidate.items()
        if key not in excluded
    }
    history = candidate.get("training_history", [])
    if history:
        compact["training_history_summary"] = {
            "epochs": len(history),
            "first": _json_safe(history[0]),
            "last": _json_safe(history[-1]),
            "best_val_loss": min(float(item["val_loss"]) for item in history),
        }
    return compact


class StrategyMemory:
    """Versioned success memory plus a separate failure ledger."""

    schema_version = "1.0"

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path).expanduser() if path else None
        self.entries: list[Dict[str, Any]] = []
        self.failures: list[Dict[str, Any]] = []

    @classmethod
    def load(cls, path: Optional[str | Path]) -> "StrategyMemory":
        memory = cls(Path(path).expanduser() if path else None)
        if memory.path is None or not memory.path.is_file():
            return memory
        payload = json.loads(memory.path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            memory.entries = [item for item in payload if isinstance(item, dict)]
            return memory
        if isinstance(payload, dict):
            memory.entries = [
                item for item in payload.get("entries", []) if isinstance(item, dict)
            ]
            memory.failures = [
                item for item in payload.get("failures", []) if isinstance(item, dict)
            ]
        return memory

    def retrieve(
        self,
        analyzer_report: Mapping[str, Any],
        top_k: int = 3,
        similarity_threshold: float = 0.75,
    ) -> list[Dict[str, Any]]:
        query_signature = _task_signature(analyzer_report)
        query_vector = _feature_vector(analyzer_report)
        matches = []
        for entry in self.entries:
            if not _compatible(query_signature, entry.get("task_signature", {})):
                continue
            stored_vector = np.asarray(entry.get("feature_vector", []), dtype=np.float32)
            similarity = _similarity(query_vector, stored_vector)
            if entry.get("task_signature", {}).get("dataset_name") == query_signature.get(
                "dataset_name"
            ):
                similarity = min(1.0, similarity + 0.05)
            if similarity >= similarity_threshold:
                matches.append({**entry, "similarity": similarity})
        matches.sort(
            key=lambda item: (
                float(item.get("similarity", 0.0)),
                -float(item.get("validation_metrics", {}).get("mae", float("inf"))),
            ),
            reverse=True,
        )
        return matches[: max(0, int(top_k))]

    def record_success(
        self,
        analyzer_report: Mapping[str, Any],
        plan: Mapping[str, Any],
        candidate: Mapping[str, Any],
        critique: Mapping[str, Any],
    ) -> None:
        signature = _task_signature(analyzer_report)
        fingerprint = plan_fingerprint(plan)
        entry = {
            "schema_version": self.schema_version,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "task_signature": _json_safe(signature),
            "feature_vector": _feature_vector(analyzer_report).tolist(),
            "analyzer_summary": _json_safe(analyzer_report.get("summary", {})),
            "plan_fingerprint": fingerprint,
            "plan": _json_safe(dict(plan)),
            "validation_metrics": _json_safe(candidate.get("validation_metrics", {})),
            "baseline_metrics": _json_safe(candidate.get("validation_baselines", {})),
            "quality_gate": _json_safe(critique.get("quality_gate", {})),
            "training_summary": {
                "best_epoch": candidate.get("best_epoch"),
                "epochs_ran": candidate.get("epochs_ran"),
                "device": candidate.get("device"),
            },
        }
        same = [
            index
            for index, current in enumerate(self.entries)
            if current.get("task_signature") == entry["task_signature"]
            and current.get("plan_fingerprint") == fingerprint
        ]
        if same:
            index = same[0]
            old_mae = float(
                self.entries[index].get("validation_metrics", {}).get("mae", float("inf"))
            )
            new_mae = float(entry["validation_metrics"].get("mae", float("inf")))
            if new_mae < old_mae:
                self.entries[index] = entry
        else:
            self.entries.append(entry)

    def record_failure(
        self,
        analyzer_report: Mapping[str, Any],
        plan: Mapping[str, Any],
        candidate: Mapping[str, Any],
        critique: Mapping[str, Any],
    ) -> None:
        self.failures.append(
            {
                "schema_version": self.schema_version,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "task_signature": _json_safe(_task_signature(analyzer_report)),
                "plan_fingerprint": plan_fingerprint(plan),
                "model_id": plan.get("model_id"),
                "validation_metrics": _json_safe(
                    candidate.get("validation_metrics", {})
                ),
                "baseline_metrics": _json_safe(
                    candidate.get("validation_baselines", {})
                ),
                "decision": critique.get("decision"),
                "diagnosis_codes": _json_safe(
                    critique.get("diagnosis_codes", [])
                ),
                "reason": critique.get("reason", ""),
                "error": candidate.get("error"),
            }
        )

    def save(self, path: Optional[str | Path] = None) -> Optional[Path]:
        destination = Path(path).expanduser() if path else self.path
        if destination is None:
            return None
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.schema_version,
            "entries": self.entries,
            "failures": self.failures[-1000:],
        }
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(_json_safe(payload), handle, ensure_ascii=False, indent=2)
            temporary = Path(handle.name)
        temporary.replace(destination)
        self.path = destination
        return destination
