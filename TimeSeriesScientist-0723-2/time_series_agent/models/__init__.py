"""Spatio-temporal forecasting models available to the executor."""

from models.registry import MODEL_CATALOG, get_model_class

__all__ = ["MODEL_CATALOG", "get_model_class"]
