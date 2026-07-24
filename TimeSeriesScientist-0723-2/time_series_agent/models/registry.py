"""Safe model catalog shared by the planner and executor."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Dict, Type


MODEL_CATALOG: Dict[str, Dict[str, Any]] = {
    "gcn": {
        "class_path": "models.gcn:GCNForecaster",
        "description": "Spatial graph convolution over the flattened history.",
        "requires_graph": True,
        "supported_window_modes": ["sliding"],
        "default_params": {"hidden_channels": 32, "dropout": 0.1},
        "allowed_params": {
            "hidden_channels": [16, 32, 64],
            "dropout": [0.0, 0.1, 0.2, 0.3],
        },
    },
    "tcn": {
        "class_path": "models.tcn:TCNForecaster",
        "description": "Shared causal temporal convolution for every node.",
        "requires_graph": False,
        "supported_window_modes": ["sliding"],
        "default_params": {
            "hidden_channels": 32,
            "kernel_size": 3,
            "dropout": 0.1,
        },
        "allowed_params": {
            "hidden_channels": [16, 32, 64],
            "kernel_size": [2, 3, 5],
            "dropout": [0.0, 0.1, 0.2, 0.3],
        },
    },
    "stgcn": {
        "class_path": "models.stgcn:STGCNForecaster",
        "description": "Joint temporal convolution and graph propagation.",
        "requires_graph": True,
        "supported_window_modes": ["sliding"],
        "default_params": {
            "hidden_channels": 32,
            "kernel_size": 3,
            "dropout": 0.1,
        },
        "allowed_params": {
            "hidden_channels": [16, 32, 64],
            "kernel_size": [2, 3, 5],
            "dropout": [0.0, 0.1, 0.2, 0.3],
        },
    },
}


def get_model_class(model_id: str) -> Type[Any]:
    """Load a registered model class without accepting an arbitrary import path."""
    if model_id not in MODEL_CATALOG:
        raise KeyError(f"Unknown model: {model_id}")
    module_name, class_name = MODEL_CATALOG[model_id]["class_path"].split(":", 1)
    return getattr(import_module(module_name), class_name)


def available_model_catalog(metadata: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Filter models by the prepared dataset's window and graph contract."""
    window_mode = metadata.get("window_mode")
    has_graph = bool(metadata.get("graph_available", False))
    available: Dict[str, Dict[str, Any]] = {}
    for model_id, specification in MODEL_CATALOG.items():
        if window_mode not in specification["supported_window_modes"]:
            continue
        if specification["requires_graph"] and not has_graph:
            continue
        available[model_id] = {
            key: value
            for key, value in specification.items()
            if key != "class_path"
        }
    return available
