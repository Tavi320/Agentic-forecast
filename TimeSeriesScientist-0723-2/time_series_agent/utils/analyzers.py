"""Deterministic diagnostics used by the spatio-temporal planner."""

from __future__ import annotations

import importlib.util
import os
import platform
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence

import numpy as np


def _safe_correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float).reshape(-1)
    right = np.asarray(right, dtype=float).reshape(-1)
    mask = np.isfinite(left) & np.isfinite(right)
    left, right = left[mask], right[mask]
    if len(left) < 3 or np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return 0.0
    return float(np.corrcoef(left, right)[0, 1])


def _autocorrelation(values: np.ndarray, lag: int) -> float:
    series = np.asarray(values, dtype=float)
    if lag <= 0 or lag >= len(series):
        return 0.0
    return _safe_correlation(series[:-lag], series[lag:])


def _ks_statistic(left: np.ndarray, right: np.ndarray) -> float:
    try:
        from scipy.stats import ks_2samp

        return float(ks_2samp(left, right).statistic)
    except Exception:
        combined = np.sort(np.unique(np.concatenate([left, right])))
        if not len(combined):
            return 0.0
        left_cdf = np.searchsorted(np.sort(left), combined, side="right") / max(len(left), 1)
        right_cdf = np.searchsorted(np.sort(right), combined, side="right") / max(len(right), 1)
        return float(np.max(np.abs(left_cdf - right_cdf)))


def _population_stability_index(
    reference: np.ndarray, recent: np.ndarray, bins: int = 10
) -> float:
    finite = reference[np.isfinite(reference)]
    if not len(finite):
        return 0.0
    edges = np.unique(np.quantile(finite, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_hist = np.histogram(reference, bins=edges)[0].astype(float)
    recent_hist = np.histogram(recent, bins=edges)[0].astype(float)
    ref_ratio = np.maximum(ref_hist / max(ref_hist.sum(), 1), 1e-6)
    recent_ratio = np.maximum(recent_hist / max(recent_hist.sum(), 1), 1e-6)
    return float(np.sum((recent_ratio - ref_ratio) * np.log(recent_ratio / ref_ratio)))


def reconstruct_training_signal(prepared: Mapping[str, Any]) -> np.ndarray:
    """Deduplicate overlapping sliding windows into one ordered train signal."""
    metadata = prepared["metadata"]
    if metadata.get("window_mode") != "sliding":
        raise ValueError("Planner analyzers currently require sliding windows")
    train = prepared["train"]
    x = np.asarray(train["x"], dtype=np.float32)
    target_indices = np.asarray(train["target_indices"], dtype=np.int64)
    if x.ndim != 4 or len(x) != len(target_indices):
        raise ValueError(f"Expected train.x [S,L,N,F], got {x.shape}")
    lookback = x.shape[1]
    time_grid = target_indices[:, None] - lookback + np.arange(lookback)[None, :]
    flat_times = time_grid.reshape(-1)
    _, first_positions = np.unique(flat_times, return_index=True)
    signal = x.reshape(-1, x.shape[2], x.shape[3])[first_positions]

    if metadata.get("normalization_mode") == "canonical":
        scaler = prepared["scaler"]
        method = metadata.get("scalers", {}).get("canonical", {}).get("method", "standard")
        if method != "none":
            signal = signal * np.asarray(scaler["std"]) + np.asarray(scaler["mean"])
    return np.asarray(signal, dtype=np.float32)


def _target_position(metadata: Mapping[str, Any]) -> int:
    inputs = list(metadata.get("selected_input_indices", [0]))
    targets = list(metadata.get("selected_target_indices", [inputs[0]]))
    if len(targets) != 1 or targets[0] not in inputs:
        raise ValueError("Planner supports exactly one target feature")
    return inputs.index(targets[0])


class DataQualityAnalyzer:
    """Check the prepared package contract and summarize preprocessing quality."""

    name = "data_quality"

    def run(self, prepared: Mapping[str, Any], signal: np.ndarray) -> Dict[str, Any]:
        metadata = prepared["metadata"]
        train = prepared["train"]
        errors = []
        if metadata.get("window_mode") != "sliding":
            errors.append("window_mode must be sliding")
        if metadata.get("normalization_mode") != "canonical":
            errors.append("normalization_mode must be canonical")
        if np.asarray(train.get("x")).ndim != 4:
            errors.append("train.x must be [S,L,N,F]")
        if np.asarray(train.get("y")).ndim != 4:
            errors.append("train.y must be [S,H,N,F]")
        if np.asarray(train.get("y")).shape[-1:] != (1,):
            errors.append("only one target feature is supported")
        if not np.isfinite(signal).all():
            errors.append("training signal contains NaN or Inf")
        scaler_meta = metadata.get("scalers", {}).get("canonical", {})
        if scaler_meta.get("fit_split") != "train":
            errors.append("canonical scaler was not fitted on train")
        return {
            "quality_passed": not errors,
            "errors": errors,
            "train_sample_count": int(len(train["x"])),
            "train_signal_shape": list(signal.shape),
            "missing_count_before_cleaning": int(metadata.get("missing_count", 0)),
            "invalid_count_before_cleaning": int(
                metadata.get("invalid_count_after_missing_handling", 0)
            ),
            "finite_after_preprocessing": bool(np.isfinite(signal).all()),
            "scaler_fit_split": scaler_meta.get("fit_split"),
            "split_target_policy": metadata.get("split_target_policy"),
        }


class TemporalAnalyzer:
    """Measure trend, volatility, seasonality, and stationarity on train only."""

    name = "temporal"

    def run(self, prepared: Mapping[str, Any], signal: np.ndarray) -> Dict[str, Any]:
        metadata = prepared["metadata"]
        position = _target_position(metadata)
        values = np.asarray(signal[..., position], dtype=float)
        aggregate = values.mean(axis=1)
        time = np.arange(len(aggregate), dtype=float)
        centered = time - time.mean()
        slope = float(np.dot(centered, aggregate) / max(np.dot(centered, centered), 1e-12))
        trend_strength = abs(slope) / (float(np.std(aggregate)) + 1e-8)
        points_per_hour = int(metadata.get("points_per_hour", 12))
        periods = {
            "hour": points_per_hour,
            "day": 24 * points_per_hour,
            "week": 7 * 24 * points_per_hour,
        }
        sampled_nodes = np.linspace(
            0, values.shape[1] - 1, min(values.shape[1], 20), dtype=int
        )
        seasonality: Dict[str, Any] = {}
        for name, lag in periods.items():
            scores = [_autocorrelation(values[:, node], lag) for node in sampled_nodes]
            seasonality[name] = {
                "lag": lag,
                "aggregate_correlation": _autocorrelation(aggregate, lag),
                "mean_node_correlation": float(np.mean(scores)),
                "strong_node_ratio": float(np.mean(np.asarray(scores) >= 0.5)),
            }
        stationarity: Dict[str, Any]
        try:
            from statsmodels.tsa.stattools import adfuller

            result = adfuller(aggregate)
            stationarity = {
                "is_stationary": bool(result[1] < 0.05),
                "p_value": float(result[1]),
            }
        except Exception as exc:
            stationarity = {"is_stationary": None, "reason": str(exc)}
        strongest_seasonality = max(
            abs(item["mean_node_correlation"]) for item in seasonality.values()
        )
        return {
            "aggregate": {
                "mean": float(np.mean(aggregate)),
                "std": float(np.std(aggregate)),
                "min": float(np.min(aggregate)),
                "max": float(np.max(aggregate)),
                "slope": slope,
                "trend_strength": float(trend_strength),
                "volatility": float(np.std(np.diff(aggregate))),
            },
            "seasonality": seasonality,
            "strongest_seasonality": float(strongest_seasonality),
            "stationarity": stationarity,
        }


def _connected_components(adjacency: np.ndarray) -> int:
    neighbors = (adjacency != 0) | (adjacency.T != 0)
    seen: set[int] = set()
    components = 0
    for start in range(len(adjacency)):
        if start in seen:
            continue
        components += 1
        stack = [start]
        seen.add(start)
        while stack:
            node = stack.pop()
            for neighbor in np.flatnonzero(neighbors[node]):
                index = int(neighbor)
                if index not in seen:
                    seen.add(index)
                    stack.append(index)
    return components


def _morans_i(values: np.ndarray, adjacency: np.ndarray) -> float:
    centered = np.asarray(values, dtype=float) - np.mean(values)
    denominator = float(np.dot(centered, centered))
    total_weight = float(np.sum(adjacency))
    if denominator < 1e-12 or total_weight < 1e-12:
        return 0.0
    numerator = float(np.sum(adjacency * centered[:, None] * centered[None, :]))
    return float(len(values) * numerator / (total_weight * denominator))


class SpatialAnalyzer:
    """Measure graph structure and data-driven spatial dependency."""

    name = "spatial"

    def run(self, prepared: Mapping[str, Any], signal: np.ndarray) -> Dict[str, Any]:
        metadata = prepared["metadata"]
        position = _target_position(metadata)
        values = np.asarray(signal[..., position], dtype=float)
        adjacency = np.asarray(prepared["graph"]["adjacency"], dtype=float)
        edge_mask = adjacency != 0
        np.fill_diagonal(edge_mask, False)
        node_count = values.shape[1]
        has_graph = bool(metadata.get("graph_available", False) and edge_mask.any())
        correlations = np.nan_to_num(np.corrcoef(values, rowvar=False))
        off_diagonal = correlations[~np.eye(node_count, dtype=bool)]
        edge_correlations = correlations[edge_mask] if edge_mask.any() else np.empty(0)
        sample_indices = np.linspace(0, len(values) - 1, min(len(values), 128), dtype=int)
        moran = (
            [_morans_i(values[index], adjacency) for index in sample_indices]
            if has_graph
            else []
        )
        return {
            "has_graph": has_graph,
            "node_count": node_count,
            "directed_edge_count": int(edge_mask.sum()),
            "graph_density": float(edge_mask.sum() / max(node_count * (node_count - 1), 1)),
            "connected_components": _connected_components(adjacency) if has_graph else node_count,
            "mean_abs_correlation": float(np.mean(np.abs(off_diagonal)))
            if off_diagonal.size
            else 0.0,
            "mean_edge_abs_correlation": float(np.mean(np.abs(edge_correlations)))
            if edge_correlations.size
            else 0.0,
            "mean_morans_i": float(np.mean(moran)) if moran else 0.0,
            "zero_degree_nodes": np.flatnonzero(~edge_mask.any(axis=1)).astype(int).tolist(),
        }


class DistributionRiskAnalyzer:
    """Detect node-level distribution drift within the training interval."""

    name = "distribution_risk"

    def run(self, prepared: Mapping[str, Any], signal: np.ndarray) -> Dict[str, Any]:
        position = _target_position(prepared["metadata"])
        values = np.asarray(signal[..., position], dtype=float)
        split = max(2, min(len(values) - 2, len(values) // 2))
        reference, recent = values[:split], values[split:]
        records = []
        for node in range(values.shape[1]):
            left, right = reference[:, node], recent[:, node]
            ks = _ks_statistic(left, right)
            psi = _population_stability_index(left, right)
            mean_shift = abs(np.mean(right) - np.mean(left)) / (np.std(left) + 1e-8)
            drift = bool(ks > 0.2 or psi > 0.25 or mean_shift > 0.5)
            records.append((node, ks, psi, float(mean_shift), drift))
        drift_nodes = [node for node, _, _, _, drift in records if drift]
        return {
            "drift_detected": bool(drift_nodes),
            "drift_node_ratio": float(len(drift_nodes) / max(len(records), 1)),
            "drift_nodes": drift_nodes,
            "mean_ks": float(np.mean([item[1] for item in records])),
            "mean_psi": float(np.mean([item[2] for item in records])),
            "mean_normalized_mean_shift": float(np.mean([item[3] for item in records])),
            "reference_steps": int(len(reference)),
            "recent_steps": int(len(recent)),
        }


class ResourceAnalyzer:
    """Report local compute availability without starting training."""

    name = "resource"

    def run(self, prepared: Mapping[str, Any], signal: np.ndarray) -> Dict[str, Any]:
        del prepared, signal
        memory_gb = None
        try:
            import psutil

            memory_gb = float(psutil.virtual_memory().total / (1024**3))
        except Exception:
            pass
        gpu_available = False
        if importlib.util.find_spec("torch") is not None:
            try:
                import torch

                gpu_available = bool(torch.cuda.is_available())
            except Exception:
                pass
        return {
            "cpu_count": int(os.cpu_count() or 1),
            "physical_memory_gb": memory_gb,
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "torch_available": importlib.util.find_spec("torch") is not None,
            "gpu_available": gpu_available,
            "recommended_hidden_channels": 64 if gpu_available else 32,
        }


@dataclass
class AnalyzerSuite:
    """Run all planner diagnostics in a stable order and build a compact summary."""

    analyzers: Sequence[Any] = (
        DataQualityAnalyzer(),
        TemporalAnalyzer(),
        SpatialAnalyzer(),
        DistributionRiskAnalyzer(),
        ResourceAnalyzer(),
    )

    def run(self, prepared: Mapping[str, Any]) -> Dict[str, Any]:
        signal = reconstruct_training_signal(prepared)
        report: Dict[str, Any] = {}
        for analyzer in self.analyzers:
            report[analyzer.name] = analyzer.run(prepared, signal)
        metadata = prepared["metadata"]
        train_x = np.asarray(prepared["train"]["x"])
        train_y = np.asarray(prepared["train"]["y"])
        report["task_signature"] = {
            "dataset_name": metadata.get("dataset_name"),
            "lookback": int(train_x.shape[1]),
            "horizon": int(train_y.shape[1]),
            "num_nodes": int(train_x.shape[2]),
            "num_features": int(train_x.shape[3]),
            "target_features": int(train_y.shape[3]),
            "window_mode": metadata.get("window_mode"),
            "normalization_mode": metadata.get("normalization_mode"),
            "has_graph": report["spatial"]["has_graph"],
        }
        temporal = report["temporal"]
        spatial = report["spatial"]
        report["summary"] = {
            "data_quality_passed": report["data_quality"]["quality_passed"],
            "has_temporal_structure": bool(
                temporal["strongest_seasonality"] >= 0.35
                or temporal["aggregate"]["trend_strength"] >= 0.05
            ),
            "has_spatial_structure": bool(
                spatial["has_graph"]
                and (
                    spatial["mean_edge_abs_correlation"] >= 0.35
                    or abs(spatial["mean_morans_i"]) >= 0.15
                )
            ),
            "drift_detected": report["distribution_risk"]["drift_detected"],
        }
        return report
