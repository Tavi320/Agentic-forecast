"""Framework-agnostic preprocessing for spatio-temporal traffic data.

Continuous signals use ``[T, N, F]`` and public windows use ``[S, T, N, F]``.
The module deliberately contains no pandas/DatetimeIndex or model-framework
dependency.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class RawSpatioTemporalData:
    signals: np.ndarray
    edge_index: np.ndarray
    edge_weight: Optional[np.ndarray]
    metadata: Dict[str, Any]


@dataclass
class GraphData:
    edge_index: np.ndarray
    edge_weight: Optional[np.ndarray]
    adjacency: np.ndarray
    metadata: Dict[str, Any]


@dataclass
class WindowData:
    x: np.ndarray
    y: np.ndarray
    target_indices: np.ndarray


@dataclass
class ASTGCNWindowData:
    week: np.ndarray
    day: np.ndarray
    recent: np.ndarray
    target: np.ndarray
    target_indices: np.ndarray


@dataclass
class DatasetSplits:
    train: Dict[str, np.ndarray]
    val: Dict[str, np.ndarray]
    test: Dict[str, np.ndarray]


@dataclass
class ScalerState:
    mean: np.ndarray
    std: np.ndarray
    method: str
    scope: str
    fit_split: str = "train"
    eps: float = 1e-6
    zero_variance_count: int = 0


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _atomic_savez(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            np.savez_compressed(handle, **arrays)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", suffix=".tmp",
        dir=path.parent, delete=False
    )
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(_json_safe(payload), handle, ensure_ascii=False, indent=2)
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


class DataLoader:
    """Read graph signals, road edges, and prepared datasets."""

    @staticmethod
    def load_signal_npz(
        filepath: Union[str, Path], data_key: str = "data",
        dtype: Optional[np.dtype] = None,
    ) -> np.ndarray:
        path = Path(filepath).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Signal file not found: {path}")
        if path.suffix.lower() != ".npz":
            raise ValueError(f"Signal file must be .npz, got {path.suffix}")
        with np.load(path, allow_pickle=False) as archive:
            if data_key not in archive.files:
                raise KeyError(
                    f"Key {data_key!r} not found in {path}; available: {archive.files}"
                )
            data = np.asarray(archive[data_key])
        if dtype is not None:
            data = data.astype(dtype, copy=False)
        logger.info("Loaded %s: shape=%s dtype=%s", path, data.shape, data.dtype)
        return data

    @staticmethod
    def load_edge_csv(
        filepath: Union[str, Path], from_column: str = "from",
        to_column: str = "to", weight_column: Optional[str] = "cost",
        strict_weight: bool = True,
    ) -> Dict[str, Optional[np.ndarray]]:
        path = Path(filepath).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Graph edge file not found: {path}")
        sources: List[int] = []
        targets: List[int] = []
        weights: List[float] = []
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            missing = [name for name in (from_column, to_column) if name not in columns]
            if missing:
                raise ValueError(f"Graph file is missing columns {missing}; found {columns}")
            weighted = bool(weight_column and weight_column in columns)
            for row_number, row in enumerate(reader, start=2):
                try:
                    source = int(row[from_column])
                    target = int(row[to_column])
                    weight = float(row[weight_column]) if weighted else None
                except (TypeError, ValueError) as exc:
                    if weighted and not strict_weight:
                        logger.warning("Skipping invalid graph row %d", row_number)
                        continue
                    raise ValueError(f"Invalid graph row {row_number}: {row}") from exc
                sources.append(source)
                targets.append(target)
                if weighted:
                    weights.append(weight)
        if not sources:
            raise ValueError(f"Graph edge file is empty: {path}")
        return {
            "edge_index": np.asarray([sources, targets], dtype=np.int64),
            "edge_weight": np.asarray(weights, dtype=np.float32) if weighted else None,
        }

    @staticmethod
    def load_raw_dataset(
        signal_path: Union[str, Path], graph_path: Optional[Union[str, Path]],
        config: Mapping[str, Any], require_graph: bool = True,
    ) -> RawSpatioTemporalData:
        signals = DataLoader.load_signal_npz(signal_path, str(config.get("signal_key", "data")))
        edge_index = np.empty((2, 0), dtype=np.int64)
        edge_weight: Optional[np.ndarray] = None
        graph_available = bool(graph_path and Path(graph_path).expanduser().is_file())
        if graph_available:
            edges = DataLoader.load_edge_csv(
                graph_path,
                str(config.get("from_column", "from")),
                str(config.get("to_column", "to")),
                config.get("weight_column", "cost"),
                bool(config.get("strict_weight", True)),
            )
            edge_index = np.asarray(edges["edge_index"])
            edge_weight = edges["edge_weight"]
        elif require_graph:
            raise FileNotFoundError(f"Graph edge file not found: {graph_path}")
        else:
            logger.warning("Graph unavailable; saving an empty graph")
        metadata = {
            "dataset_name": config.get("name", "unknown"),
            "signal_path": str(Path(signal_path).expanduser()),
            "graph_path": str(Path(graph_path).expanduser()) if graph_path else None,
            "graph_available": graph_available,
            "signal_key": config.get("signal_key", "data"),
            "points_per_hour": int(config.get("points_per_hour", 12)),
            "frequency_minutes": int(config.get("frequency_minutes", 5)),
        }
        return RawSpatioTemporalData(signals, edge_index, edge_weight, metadata)

    @staticmethod
    def load_prepared_split(
        filepath: Union[str, Path], required_keys: Sequence[str]
    ) -> Dict[str, np.ndarray]:
        path = Path(filepath).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Prepared file not found: {path}")
        with np.load(path, allow_pickle=False) as archive:
            missing = [key for key in required_keys if key not in archive.files]
            if missing:
                raise KeyError(f"{path} is missing keys {missing}")
            return {key: np.asarray(archive[key]) for key in archive.files}

    @staticmethod
    def load_prepared_dataset(
        directory: Union[str, Path], window_mode: Optional[str] = None
    ) -> Dict[str, Any]:
        root = Path(directory).expanduser()
        metadata_path = root / "metadata.json"
        if not metadata_path.is_file():
            raise FileNotFoundError(f"Prepared metadata not found: {metadata_path}")
        with metadata_path.open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        mode = window_mode or metadata.get("window_mode")
        if mode == "sliding":
            keys = ["x", "y", "target_indices"]
        elif mode == "astgcn":
            keys = ["week", "day", "recent", "target", "target_indices"]
        else:
            raise ValueError(f"Unknown window mode: {mode}")
        package: Dict[str, Any] = {
            name: DataLoader.load_prepared_split(root / f"{name}.npz", keys)
            for name in ("train", "val", "test")
        }
        package["graph"] = DataLoader.load_prepared_split(
            root / "graph.npz", ["edge_index", "edge_weight", "adjacency"]
        )
        package["scaler"] = DataLoader.load_prepared_split(root / "scaler.npz", [])
        package["metadata"] = metadata
        analysis_path = root / "analysis.json"
        if analysis_path.is_file():
            with analysis_path.open("r", encoding="utf-8") as handle:
                package["analysis"] = json.load(handle)
        return package


class DataPreprocessor:
    """Clean, scale, and construct graphs for ``[T,N,F]`` signals."""

    @staticmethod
    def ensure_spatiotemporal_shape(data: np.ndarray, allow_2d: bool = True) -> np.ndarray:
        array = np.asarray(data)
        if array.ndim == 2 and allow_2d:
            array = array[..., None]
        if array.ndim != 3 or any(size <= 0 for size in array.shape):
            raise ValueError(f"Expected non-empty [T,N,F], got {array.shape}")
        return array

    @staticmethod
    def select_features(data: np.ndarray, feature_indices: Sequence[int]) -> np.ndarray:
        array = DataPreprocessor.ensure_spatiotemporal_shape(data, False)
        indices = [int(item) for item in feature_indices]
        if not indices:
            raise ValueError("feature_indices must not be empty")
        if len(indices) != len(set(indices)):
            raise ValueError(f"Duplicate feature indices: {indices}")
        if min(indices) < 0 or max(indices) >= array.shape[2]:
            raise IndexError(f"Feature indices out of range: {indices}")
        return np.ascontiguousarray(array[..., indices])

    @staticmethod
    def cast_dtype(data: np.ndarray, dtype: np.dtype = np.float32) -> np.ndarray:
        dtype = np.dtype(dtype)
        if not np.issubdtype(dtype, np.floating):
            raise ValueError(f"Signals require floating dtype, got {dtype}")
        return np.asarray(data).astype(dtype, copy=False)

    @staticmethod
    def build_missing_mask(
        data: np.ndarray, null_value: Optional[float] = None, atol: float = 1e-8
    ) -> np.ndarray:
        array = np.asarray(data)
        mask = ~np.isfinite(array)
        if null_value is not None:
            mask |= np.isclose(array, null_value, atol=atol, rtol=0, equal_nan=False)
        return mask

    @staticmethod
    def handle_missing_values(
        data: np.ndarray, strategy: str = "temporal_interpolate",
        null_value: Optional[float] = None, fallback: str = "zero",
    ) -> Tuple[np.ndarray, np.ndarray]:
        array = DataPreprocessor.cast_dtype(
            DataPreprocessor.ensure_spatiotemporal_shape(data), np.float32
        )
        mask = DataPreprocessor.build_missing_mask(array, null_value)
        clean = array.copy()
        if not mask.any():
            return clean, mask
        clean[mask] = np.nan
        if strategy == "none":
            return clean, mask
        if strategy == "zero":
            clean[mask] = 0
            return clean, mask
        if strategy == "drop_timestep":
            valid = ~mask.any(axis=(1, 2))
            if not valid.any():
                raise ValueError("drop_timestep would remove every time step")
            return np.ascontiguousarray(clean[valid]), mask
        if strategy not in {"temporal_interpolate", "forward_fill", "backward_fill"}:
            raise ValueError(f"Unknown missing strategy: {strategy}")
        flat = clean.reshape(len(clean), -1)
        finite_all = flat[np.isfinite(flat)]
        if fallback == "zero":
            fallback_value = 0.0
        elif fallback == "global_mean":
            fallback_value = float(finite_all.mean()) if finite_all.size else 0.0
        elif fallback == "error":
            fallback_value = None
        else:
            raise ValueError(f"Unknown fallback: {fallback}")
        positions = np.arange(len(flat))
        for column in flat.T:
            valid = np.isfinite(column)
            if not valid.any():
                if fallback_value is None:
                    raise ValueError("A node-feature series is entirely missing")
                column[:] = fallback_value
            elif strategy == "temporal_interpolate":
                column[:] = np.interp(positions, positions[valid], column[valid])
            elif strategy == "forward_fill":
                for index in range(1, len(column)):
                    if not np.isfinite(column[index]):
                        column[index] = column[index - 1]
                column[~np.isfinite(column)] = column[valid][0]
            else:
                for index in range(len(column) - 2, -1, -1):
                    if not np.isfinite(column[index]):
                        column[index] = column[index + 1]
                column[~np.isfinite(column)] = column[valid][-1]
        return np.ascontiguousarray(flat.reshape(clean.shape)), mask

    @staticmethod
    def detect_invalid_values(
        data: np.ndarray, min_value: Optional[float] = 0,
        max_value: Optional[float] = None,
    ) -> Dict[str, np.ndarray]:
        array = np.asarray(data)
        non_finite = ~np.isfinite(array)
        below = np.isfinite(array) & (array < min_value) if min_value is not None else np.zeros(array.shape, bool)
        above = np.isfinite(array) & (array > max_value) if max_value is not None else np.zeros(array.shape, bool)
        return {"non_finite": non_finite, "below_min": below, "above_max": above,
                "combined": non_finite | below | above}

    @staticmethod
    def handle_invalid_values(
        data: np.ndarray, invalid_mask: np.ndarray,
        strategy: str = "temporal_interpolate", min_value: Optional[float] = 0,
        max_value: Optional[float] = None, fallback: str = "zero",
    ) -> np.ndarray:
        array = DataPreprocessor.cast_dtype(data)
        mask = np.asarray(invalid_mask, dtype=bool)
        if mask.shape != array.shape:
            raise ValueError("invalid mask shape does not match signals")
        if not mask.any() or strategy == "none":
            return array.copy()
        clean = array.copy()
        if strategy == "zero":
            clean[mask] = 0
            return clean
        if strategy == "clip_physical":
            clean[~np.isfinite(clean)] = 0
            if min_value is not None:
                clean = np.maximum(clean, min_value)
            if max_value is not None:
                clean = np.minimum(clean, max_value)
            return clean.astype(np.float32, copy=False)
        if strategy == "temporal_interpolate":
            clean[mask] = np.nan
            return DataPreprocessor.handle_missing_values(clean, fallback=fallback)[0]
        raise ValueError(f"Unknown invalid strategy: {strategy}")

    @staticmethod
    def fit_scaler(
        train_data: np.ndarray, method: str = "standard", scope: str = "global",
        eps: float = 1e-6,
    ) -> ScalerState:
        array = np.asarray(train_data, dtype=np.float32)
        if array.ndim < 3 or not np.isfinite(array).all():
            raise ValueError("Scaler input must be finite and end in [N,F]")
        if method not in {"standard", "minmax", "none"}:
            raise ValueError(f"Unsupported scaler method: {method}")
        if scope not in {"global", "per_node"}:
            raise ValueError(f"Unsupported scaler scope: {scope}")
        axes = tuple(range(array.ndim - 1)) if scope == "global" else tuple(range(array.ndim - 2))
        if method == "none":
            shape = [1] * array.ndim
            shape[-1] = array.shape[-1]
            if scope == "per_node":
                shape[-2] = array.shape[-2]
            mean = np.zeros(shape, np.float32)
            scale = np.ones(shape, np.float32)
            zeros = 0
        else:
            mean = (np.min(array, axis=axes, keepdims=True) if method == "minmax"
                    else np.mean(array, axis=axes, keepdims=True))
            raw = ((np.max(array, axis=axes, keepdims=True) - mean) if method == "minmax"
                   else np.std(array, axis=axes, keepdims=True))
            zero_mask = raw < eps
            zeros = int(zero_mask.sum())
            scale = np.where(zero_mask, 1, raw)
        return ScalerState(np.asarray(mean, np.float32), np.asarray(scale, np.float32),
                           method, scope, "train", float(eps), zeros)

    @staticmethod
    def transform(data: np.ndarray, scaler: ScalerState) -> np.ndarray:
        array = np.asarray(data, dtype=np.float32)
        result = array.copy() if scaler.method == "none" else (array - scaler.mean) / scaler.std
        if not np.isfinite(result).all():
            raise ValueError("Scaled data contains NaN or Inf")
        return result.astype(np.float32, copy=False)

    @staticmethod
    def inverse_transform(data: np.ndarray, scaler: ScalerState) -> np.ndarray:
        array = np.asarray(data, dtype=np.float32)
        return array.copy() if scaler.method == "none" else (array * scaler.std + scaler.mean).astype(np.float32)

    @staticmethod
    def build_adjacency_matrix(
        edge_index: np.ndarray, edge_weight: Optional[np.ndarray], num_nodes: int,
        mode: str = "binary", directed: bool = True, add_self_loop: bool = False,
        sigma: Optional[float] = None, threshold: Optional[float] = None,
        aggregation: str = "max",
    ) -> np.ndarray:
        edges = np.asarray(edge_index)
        if edges.ndim != 2 or edges.shape[0] != 2:
            raise ValueError(f"edge_index must be [2,E], got {edges.shape}")
        if edges.size and (edges.min() < 0 or edges.max() >= num_nodes):
            raise ValueError("Graph node id is out of range")
        weights = None if edge_weight is None else np.asarray(edge_weight, np.float32)
        if weights is not None and weights.shape != (edges.shape[1],):
            raise ValueError("edge_weight length does not match edge count")
        if mode not in {"binary", "distance", "gaussian"}:
            raise ValueError(f"Unknown adjacency mode: {mode}")
        if mode != "binary" and weights is None:
            raise ValueError(f"{mode} adjacency requires edge weights")
        if mode == "gaussian" and (sigma is None or sigma <= 0):
            raise ValueError("Gaussian adjacency requires sigma > 0")
        if aggregation not in {"max", "last", "mean"}:
            raise ValueError(f"Unknown edge aggregation: {aggregation}")
        matrix = np.zeros((num_nodes, num_nodes), np.float32)
        counts = np.zeros_like(matrix, np.int32) if aggregation == "mean" else None
        for index, (source, target) in enumerate(edges.T):
            value = 1.0 if mode == "binary" else float(weights[index])
            if mode == "gaussian":
                value = float(np.exp(-(value**2) / (sigma**2)))
                if threshold is not None and value < threshold:
                    value = 0.0
            pairs = [(int(source), int(target))]
            if not directed:
                pairs.append((int(target), int(source)))
            for row, column in pairs:
                if aggregation == "last":
                    matrix[row, column] = value
                elif aggregation == "max":
                    matrix[row, column] = max(matrix[row, column], value)
                else:
                    matrix[row, column] += value
                    counts[row, column] += 1
        if counts is not None:
            valid = counts > 0
            matrix[valid] /= counts[valid]
        if add_self_loop:
            np.fill_diagonal(matrix, 1)
        return matrix

    @staticmethod
    def normalize_adjacency(
        adjacency: np.ndarray, method: str = "none", eps: float = 1e-6
    ) -> np.ndarray:
        matrix = np.asarray(adjacency, np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Adjacency must be square")
        if method == "none":
            return matrix.copy()
        degree = matrix.sum(axis=1)
        if method == "random_walk":
            inverse = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > eps)
            return (inverse[:, None] * matrix).astype(np.float32)
        if method == "symmetric":
            inverse = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > eps)
            return (inverse[:, None] * matrix * inverse[None, :]).astype(np.float32)
        raise ValueError(f"Unknown adjacency normalization: {method}")


class DataSplitter:
    """Construct supervised windows and chronological splits."""

    @staticmethod
    def compute_split_boundaries(
        sequence_length: int, train_ratio: float = 0.6,
        val_ratio: float = 0.2, test_ratio: float = 0.2,
    ) -> Dict[str, int]:
        ratios = np.asarray([train_ratio, val_ratio, test_ratio], float)
        if sequence_length <= 0 or (ratios <= 0).any() or not np.isclose(ratios.sum(), 1):
            raise ValueError("Split ratios must be positive and sum to one")
        train_end = int(sequence_length * train_ratio)
        val_end = int(sequence_length * (train_ratio + val_ratio))
        if not 0 < train_end < val_end < sequence_length:
            raise ValueError("Split configuration creates an empty segment")
        return {"train_start": 0, "train_end": train_end, "val_start": train_end,
                "val_end": val_end, "test_start": val_end, "test_end": sequence_length}

    @staticmethod
    def _validate_window_arguments(
        sequence_length: int, input_length: int, horizon: int, stride: int
    ) -> None:
        if min(input_length, horizon, stride) <= 0:
            raise ValueError("Window arguments must be positive")
        if sequence_length < input_length + horizon:
            raise ValueError("Sequence is too short for one window")

    @staticmethod
    def create_sliding_windows(
        data: np.ndarray, input_length: int, horizon: int, stride: int = 1,
        target_feature_indices: Optional[Sequence[int]] = None,
    ) -> WindowData:
        array = DataPreprocessor.ensure_spatiotemporal_shape(data, False)
        DataSplitter._validate_window_arguments(len(array), input_length, horizon, stride)
        target_indices = np.arange(input_length, len(array) - horizon + 1, stride, dtype=np.int64)
        features = list(range(array.shape[2])) if target_feature_indices is None else [int(x) for x in target_feature_indices]
        if not features or min(features) < 0 or max(features) >= array.shape[2]:
            raise IndexError(f"Invalid target features: {features}")
        x = np.empty((len(target_indices), input_length, array.shape[1], array.shape[2]), array.dtype)
        y = np.empty((len(target_indices), horizon, array.shape[1], len(features)), array.dtype)
        for sample, start in enumerate(target_indices):
            x[sample] = array[start - input_length:start]
            y[sample] = array[start:start + horizon, :, features]
        return WindowData(x, y, target_indices)

    @staticmethod
    def _search_history_ranges(
        sequence_length: int, num_segments: int, target_start: int,
        segment_length: int, period_steps: int,
    ) -> Optional[List[Tuple[int, int]]]:
        if num_segments < 0 or target_start + segment_length > sequence_length:
            return None
        ranges = []
        for offset in range(1, num_segments + 1):
            start = target_start - period_steps * offset
            if start < 0:
                return None
            ranges.append((start, start + segment_length))
        return ranges[::-1]

    @staticmethod
    def create_astgcn_windows(
        data: np.ndarray, num_weeks: int, num_days: int, num_hours: int,
        horizon: int, points_per_hour: int = 12,
        target_feature_indices: Optional[Sequence[int]] = None,
    ) -> ASTGCNWindowData:
        array = DataPreprocessor.ensure_spatiotemporal_shape(data, False)
        if min(horizon, points_per_hour) <= 0 or min(num_weeks, num_days, num_hours) < 0:
            raise ValueError("Invalid ASTGCN window arguments")
        if not any((num_weeks, num_days, num_hours)):
            raise ValueError("At least one ASTGCN dependency is required")
        features = list(range(array.shape[2])) if target_feature_indices is None else [int(x) for x in target_feature_indices]
        valid = []
        for target_start in range(len(array) - horizon + 1):
            week = DataSplitter._search_history_ranges(len(array), num_weeks, target_start, horizon, 7 * 24 * points_per_hour)
            day = DataSplitter._search_history_ranges(len(array), num_days, target_start, horizon, 24 * points_per_hour)
            recent = DataSplitter._search_history_ranges(len(array), num_hours, target_start, horizon, points_per_hour)
            if week is not None and day is not None and recent is not None:
                valid.append((target_start, week, day, recent))
        if not valid:
            raise ValueError("Sequence is too short for ASTGCN windows")
        count, nodes, feature_count = len(valid), array.shape[1], array.shape[2]
        week_out = np.empty((count, num_weeks * horizon, nodes, feature_count), array.dtype)
        day_out = np.empty((count, num_days * horizon, nodes, feature_count), array.dtype)
        recent_out = np.empty((count, num_hours * horizon, nodes, feature_count), array.dtype)
        target_out = np.empty((count, horizon, nodes, len(features)), array.dtype)
        target_indices = np.empty(count, np.int64)
        for sample, (start, week, day, recent) in enumerate(valid):
            week_out[sample] = np.concatenate([array[a:b] for a, b in week]) if week else np.empty((0, nodes, feature_count))
            day_out[sample] = np.concatenate([array[a:b] for a, b in day]) if day else np.empty((0, nodes, feature_count))
            recent_out[sample] = np.concatenate([array[a:b] for a, b in recent]) if recent else np.empty((0, nodes, feature_count))
            target_out[sample] = array[start:start + horizon, :, features]
            target_indices[sample] = start
        return ASTGCNWindowData(week_out, day_out, recent_out, target_out, target_indices)

    @staticmethod
    def _sample_dict(
        samples: Union[WindowData, ASTGCNWindowData], mask: np.ndarray
    ) -> Dict[str, np.ndarray]:
        fields = (("x", "y", "target_indices") if isinstance(samples, WindowData)
                  else ("week", "day", "recent", "target", "target_indices"))
        return {field: np.asarray(getattr(samples, field))[mask] for field in fields}

    @staticmethod
    def split_by_target_time(
        samples: Union[WindowData, ASTGCNWindowData], train_end: int, val_end: int,
        horizon: int, target_policy: str = "full_target_inside",
    ) -> DatasetSplits:
        indices = np.asarray(samples.target_indices)
        if target_policy == "full_target_inside":
            ends = indices + horizon
            masks = (ends <= train_end,
                     (indices >= train_end) & (ends <= val_end),
                     indices >= val_end)
        elif target_policy == "target_start":
            masks = (indices < train_end,
                     (indices >= train_end) & (indices < val_end),
                     indices >= val_end)
        else:
            raise ValueError(f"Unknown target policy: {target_policy}")
        return DatasetSplits(*(DataSplitter._sample_dict(samples, mask) for mask in masks))

    @staticmethod
    def split_by_sample_ratio_legacy(
        samples: ASTGCNWindowData, train_ratio: float = 0.6, val_ratio: float = 0.2
    ) -> DatasetSplits:
        if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
            raise ValueError("Invalid legacy split ratios")
        count = len(samples.target_indices)
        train_end, val_end = int(count * train_ratio), int(count * (train_ratio + val_ratio))
        positions = np.arange(count)
        return DatasetSplits(
            DataSplitter._sample_dict(samples, positions < train_end),
            DataSplitter._sample_dict(samples, (positions >= train_end) & (positions < val_end)),
            DataSplitter._sample_dict(samples, positions >= val_end),
        )

    @staticmethod
    def save_prepared_splits(
        output_directory: Union[str, Path], splits: DatasetSplits, graph: GraphData,
        scaler: Union[ScalerState, Mapping[str, ScalerState]], metadata: Mapping[str, Any],
        analysis: Optional[Mapping[str, Any]] = None, overwrite: bool = False,
    ) -> None:
        root = Path(output_directory).expanduser()
        paths = [root / f"{name}.npz" for name in ("train", "val", "test")]
        paths += [root / "graph.npz", root / "scaler.npz", root / "metadata.json"]
        if not overwrite and any(path.exists() for path in paths):
            raise FileExistsError(f"Prepared files already exist in {root}")
        root.mkdir(parents=True, exist_ok=True)
        for name in ("train", "val", "test"):
            _atomic_savez(root / f"{name}.npz", getattr(splits, name))
        _atomic_savez(root / "graph.npz", {
            "edge_index": np.asarray(graph.edge_index, np.int64),
            "edge_weight": (np.asarray(graph.edge_weight, np.float32) if graph.edge_weight is not None else np.empty(0, np.float32)),
            "adjacency": np.asarray(graph.adjacency, np.float32),
        })
        states = {"canonical": scaler} if isinstance(scaler, ScalerState) else dict(scaler)
        arrays: Dict[str, np.ndarray] = {}
        state_metadata: Dict[str, Any] = {}
        for name, state in states.items():
            prefix = "" if name == "canonical" else f"{name}_"
            arrays[f"{prefix}mean"] = np.asarray(state.mean, np.float32)
            arrays[f"{prefix}std"] = np.asarray(state.std, np.float32)
            state_metadata[name] = {"method": state.method, "scope": state.scope,
                                    "fit_split": state.fit_split, "eps": state.eps,
                                    "zero_variance_count": state.zero_variance_count}
        _atomic_savez(root / "scaler.npz", arrays)
        final_metadata = dict(metadata)
        final_metadata["scalers"] = state_metadata
        _atomic_json(root / "metadata.json", final_metadata)
        if analysis is not None:
            _atomic_json(root / "analysis.json", analysis)


class DataValidator:
    """Validate tensor, graph, window, split, and scaler contracts."""

    @staticmethod
    def _new() -> Dict[str, Any]:
        return {"is_valid": True, "errors": [], "warnings": [], "info": {}}

    @staticmethod
    def _done(result: Dict[str, Any]) -> Dict[str, Any]:
        result["is_valid"] = not result["errors"]
        return result

    @staticmethod
    def validate_raw_signals(
        data: np.ndarray, expected_num_nodes: int = 170,
        expected_num_features: Optional[int] = None,
        min_sequence_length: Optional[int] = None,
    ) -> Dict[str, Any]:
        result = DataValidator._new()
        if not isinstance(data, np.ndarray):
            result["errors"].append("signals must be a NumPy array")
            return DataValidator._done(result)
        result["info"].update({"shape": list(data.shape), "dtype": str(data.dtype)})
        if data.ndim != 3:
            result["errors"].append(f"signals must be [T,N,F], got {data.shape}")
            return DataValidator._done(result)
        time_steps, nodes, features = data.shape
        if min(data.shape) <= 0:
            result["errors"].append("signals contain an empty dimension")
        if nodes != expected_num_nodes:
            result["errors"].append(f"expected {expected_num_nodes} nodes, got {nodes}")
        if expected_num_features is not None and features != expected_num_features:
            result["errors"].append(f"expected {expected_num_features} features, got {features}")
        if min_sequence_length is not None and time_steps < min_sequence_length:
            result["errors"].append(f"need at least {min_sequence_length} time steps")
        if not np.issubdtype(data.dtype, np.number):
            result["errors"].append("signals must be numeric")
            return DataValidator._done(result)
        nan_count, inf_count = int(np.isnan(data).sum()), int(np.isinf(data).sum())
        negative_count = int((np.isfinite(data) & (data < 0)).sum())
        finite = np.where(np.isfinite(data), data, np.nan)
        all_missing = np.isnan(finite).all(axis=0)
        with np.errstate(invalid="ignore"):
            constant = np.isfinite(np.nanstd(finite, axis=0)) & (np.nanstd(finite, axis=0) == 0)
        result["info"].update({"nan_count": nan_count, "inf_count": inf_count,
                               "negative_count": negative_count,
                               "all_missing_node_features": int(all_missing.sum()),
                               "constant_node_features": np.argwhere(constant)[:20].tolist()})
        if nan_count or inf_count:
            result["warnings"].append(f"found {nan_count} NaN and {inf_count} Inf")
        if all_missing.any():
            result["errors"].append(f"{int(all_missing.sum())} series are entirely missing")
        if negative_count:
            result["warnings"].append(f"found {negative_count} negative values")
        if constant.any():
            result["warnings"].append(f"{int(constant.sum())} series have zero variance")
        return DataValidator._done(result)

    @staticmethod
    def validate_selected_features(
        data: np.ndarray, expected_num_nodes: int, expected_num_features: int
    ) -> Dict[str, Any]:
        return DataValidator.validate_raw_signals(data, expected_num_nodes, expected_num_features)

    @staticmethod
    def validate_graph_edges(
        edge_index: np.ndarray, edge_weight: Optional[np.ndarray], num_nodes: int
    ) -> Dict[str, Any]:
        result = DataValidator._new()
        edges = np.asarray(edge_index)
        result["info"]["shape"] = list(edges.shape)
        if edges.ndim != 2 or edges.shape[0] != 2:
            result["errors"].append(f"edge_index must be [2,E], got {edges.shape}")
            return DataValidator._done(result)
        count = edges.shape[1]
        result["info"]["edge_count"] = count
        if count == 0:
            result["errors"].append("graph has no edges")
            return DataValidator._done(result)
        if not np.issubdtype(edges.dtype, np.integer):
            result["errors"].append("edge ids must be integers")
        elif edges.min() < 0 or edges.max() >= num_nodes:
            result["errors"].append("edge id is outside node range")
        if edge_weight is not None:
            weights = np.asarray(edge_weight)
            if weights.shape != (count,):
                result["errors"].append("edge weights do not match edge count")
            elif not np.isfinite(weights).all():
                result["errors"].append("edge weights contain NaN/Inf")
        result["info"].update({
            "duplicate_edges": int(count - len(np.unique(edges.T, axis=0))),
            "self_loops": int((edges[0] == edges[1]).sum()),
            "isolated_nodes": np.setdiff1d(np.arange(num_nodes), np.unique(edges)).tolist(),
        })
        return DataValidator._done(result)

    @staticmethod
    def validate_adjacency(
        adjacency: np.ndarray, num_nodes: int, require_symmetric: bool = False
    ) -> Dict[str, Any]:
        result = DataValidator._new()
        matrix = np.asarray(adjacency)
        if matrix.shape != (num_nodes, num_nodes):
            result["errors"].append(f"adjacency expected {(num_nodes, num_nodes)}, got {matrix.shape}")
            return DataValidator._done(result)
        if not np.issubdtype(matrix.dtype, np.number) or not np.isfinite(matrix).all():
            result["errors"].append("adjacency must be finite and numeric")
        symmetric = bool(np.allclose(matrix, matrix.T))
        if require_symmetric and not symmetric:
            result["errors"].append("adjacency is not symmetric")
        nonzero = matrix != 0
        result["info"].update({"shape": list(matrix.shape),
                               "density": float(nonzero.sum() / matrix.size),
                               "is_symmetric": symmetric,
                               "nonzero_diagonal": int(np.count_nonzero(np.diag(matrix))),
                               "zero_in_degree_nodes": np.flatnonzero(nonzero.sum(0) == 0).tolist(),
                               "zero_out_degree_nodes": np.flatnonzero(nonzero.sum(1) == 0).tolist()})
        return DataValidator._done(result)

    @staticmethod
    def validate_split_config(
        train_ratio: float, val_ratio: float, test_ratio: float
    ) -> Dict[str, Any]:
        result = DataValidator._new()
        ratios = [train_ratio, val_ratio, test_ratio]
        if any(item <= 0 or item >= 1 for item in ratios):
            result["errors"].append("split ratios must be between zero and one")
        if not np.isclose(sum(ratios), 1):
            result["errors"].append("split ratios must sum to one")
        result["info"]["ratios"] = ratios
        return DataValidator._done(result)

    @staticmethod
    def validate_windows(
        windows: WindowData, input_length: int, horizon: int, num_nodes: int,
        num_features: int, target_features: int,
    ) -> Dict[str, Any]:
        result = DataValidator._new()
        expected = {"x": (input_length, num_nodes, num_features),
                    "y": (horizon, num_nodes, target_features)}
        for field, tail in expected.items():
            array = np.asarray(getattr(windows, field))
            if array.ndim != 4 or array.shape[1:] != tail:
                result["errors"].append(f"{field} has invalid shape {array.shape}")
            elif not np.isfinite(array).all():
                result["errors"].append(f"{field} contains NaN/Inf")
        count = len(windows.target_indices)
        if len(windows.x) != count or len(windows.y) != count:
            result["errors"].append("window sample counts differ")
        if count and not np.all(np.diff(windows.target_indices) > 0):
            result["errors"].append("target indices are not strictly increasing")
        result["info"]["sample_count"] = count
        return DataValidator._done(result)

    @staticmethod
    def validate_astgcn_windows(
        windows: ASTGCNWindowData, num_weeks: int, num_days: int, num_hours: int,
        horizon: int, num_nodes: int, num_features: int, target_features: int,
    ) -> Dict[str, Any]:
        result = DataValidator._new()
        expected = {"week": (num_weeks * horizon, num_nodes, num_features),
                    "day": (num_days * horizon, num_nodes, num_features),
                    "recent": (num_hours * horizon, num_nodes, num_features),
                    "target": (horizon, num_nodes, target_features)}
        counts = [len(windows.target_indices)]
        for field, tail in expected.items():
            array = np.asarray(getattr(windows, field))
            counts.append(len(array))
            if array.ndim != 4 or array.shape[1:] != tail:
                result["errors"].append(f"{field} has invalid shape {array.shape}")
            elif not np.isfinite(array).all():
                result["errors"].append(f"{field} contains NaN/Inf")
        if len(set(counts)) != 1:
            result["errors"].append("ASTGCN sample counts differ")
        if counts[0] and not np.all(np.diff(windows.target_indices) > 0):
            result["errors"].append("target indices are not increasing")
        result["info"]["sample_count"] = counts[0]
        return DataValidator._done(result)

    @staticmethod
    def validate_splits(splits: DatasetSplits, window_mode: str) -> Dict[str, Any]:
        result = DataValidator._new()
        required = ({"x", "y", "target_indices"} if window_mode == "sliding"
                    else {"week", "day", "recent", "target", "target_indices"})
        ranges: Dict[str, Tuple[int, int]] = {}
        tails: Dict[str, Tuple[int, ...]] = {}
        for name in ("train", "val", "test"):
            split = getattr(splits, name)
            missing = required - set(split)
            if missing:
                result["errors"].append(f"{name} missing {sorted(missing)}")
                continue
            indices = np.asarray(split["target_indices"])
            if not len(indices):
                result["errors"].append(f"{name} split is empty")
                continue
            ranges[name] = (int(indices.min()), int(indices.max()))
            if not np.all(np.diff(indices) > 0):
                result["errors"].append(f"{name} indices are not increasing")
            for field in required - {"target_indices"}:
                array = np.asarray(split[field])
                if len(array) != len(indices) or not np.isfinite(array).all():
                    result["errors"].append(f"{name}.{field} is invalid")
                if field in tails and tails[field] != array.shape[1:]:
                    result["errors"].append(f"{field} shape differs across splits")
                tails[field] = array.shape[1:]
        if len(ranges) == 3:
            if ranges["train"][1] >= ranges["val"][0] or ranges["val"][1] >= ranges["test"][0]:
                result["errors"].append("split target ranges overlap")
        result["info"]["target_ranges"] = ranges
        return DataValidator._done(result)

    @staticmethod
    def validate_scaler(scaler: ScalerState, sample_shape: Tuple[int, ...]) -> Dict[str, Any]:
        result = DataValidator._new()
        if scaler.mean.shape != scaler.std.shape:
            result["errors"].append("scaler mean/std shapes differ")
        if not np.isfinite(scaler.mean).all() or not np.isfinite(scaler.std).all() or (scaler.std <= 0).any():
            result["errors"].append("scaler statistics are invalid")
        try:
            np.broadcast_shapes(sample_shape, scaler.mean.shape)
        except ValueError:
            result["errors"].append("scaler cannot broadcast to sample shape")
        if scaler.fit_split != "train":
            result["errors"].append("scaler was not fitted on train")
        if scaler.method not in {"standard", "minmax", "none"}:
            result["errors"].append("unknown scaler method")
        if scaler.scope not in {"global", "per_node", "legacy_sample_axis"}:
            result["errors"].append("unknown scaler scope")
        result["info"].update({"mean_shape": list(scaler.mean.shape),
                               "std_shape": list(scaler.std.shape),
                               "zero_variance_count": scaler.zero_variance_count})
        return DataValidator._done(result)


class DataAnalyzer:
    """Analyze cleaned, unnormalized spatio-temporal signals."""

    @staticmethod
    def get_basic_stats(
        data: np.ndarray, feature_names: Optional[Sequence[str]] = None,
        top_k: int = 10,
    ) -> Dict[str, Any]:
        array = DataPreprocessor.ensure_spatiotemporal_shape(data, False)
        names = list(feature_names or [f"feature_{i}" for i in range(array.shape[2])])
        if len(names) != array.shape[2]:
            raise ValueError("feature_names length does not match F")
        features = {}
        for index, name in enumerate(names):
            values = array[..., index]
            finite = values[np.isfinite(values)]
            try:
                from scipy.stats import skew, kurtosis
                skewness, excess = float(skew(finite, bias=False)), float(kurtosis(finite, bias=False))
            except Exception:
                skewness, excess = float("nan"), float("nan")
            features[name] = {"count": int(finite.size), "mean": float(finite.mean()),
                              "std": float(finite.std()), "min": float(finite.min()),
                              "q25": float(np.quantile(finite, .25)),
                              "median": float(np.median(finite)),
                              "q75": float(np.quantile(finite, .75)), "max": float(finite.max()),
                              "skewness": skewness, "kurtosis": excess,
                              "zero_ratio": float(np.mean(finite == 0)),
                              "missing_ratio": float(1 - finite.size / values.size)}
        node_mean, node_std = np.nanmean(array, 0), np.nanstd(array, 0)
        node_zero = np.mean(array == 0, 0)
        k = min(max(top_k, 1), array.shape[1])
        return {"features": features,
                "per_node": {"mean": node_mean, "std": node_std,
                             "min": np.nanmin(array, 0), "max": np.nanmax(array, 0),
                             "zero_ratio": node_zero},
                "summary": {"highest_mean_nodes": np.argsort(node_mean[:, 0])[-k:][::-1].tolist(),
                            "lowest_mean_nodes": np.argsort(node_mean[:, 0])[:k].tolist(),
                            "highest_variability_nodes": np.argsort(node_std[:, 0])[-k:][::-1].tolist(),
                            "highest_zero_ratio_nodes": np.argsort(node_zero[:, 0])[-k:][::-1].tolist(),
                            "zero_variance_node_features": np.argwhere(node_std == 0).tolist()}}

    @staticmethod
    def analyze_missing_patterns(mask: np.ndarray, top_k: int = 10) -> Dict[str, Any]:
        missing = np.asarray(mask, bool)
        if missing.ndim != 3:
            raise ValueError("missing mask must be [T,N,F]")
        node_rates = missing.mean(axis=(0, 2))
        longest = 0
        for column in missing.reshape(len(missing), -1).T:
            run = 0
            for value in column:
                run = run + 1 if value else 0
                longest = max(longest, run)
        k = min(max(top_k, 1), missing.shape[1])
        return {"total_missing": int(missing.sum()), "total_missing_ratio": float(missing.mean()),
                "node_missing_ratio": node_rates,
                "missing_nodes_per_timestep": missing.any(2).sum(1),
                "max_consecutive_missing": longest,
                "highest_missing_nodes": np.argsort(node_rates)[-k:][::-1].tolist(),
                "all_nodes_missing_timesteps": np.flatnonzero(missing.all(axis=(1, 2))).tolist(),
                "all_time_missing_node_features": np.argwhere(missing.all(0)).tolist()}

    @staticmethod
    def _lag_correlation(series: np.ndarray, lag: int) -> Optional[float]:
        if lag <= 0 or len(series) <= lag:
            return None
        left, right = series[:-lag], series[lag:]
        if np.std(left) == 0 or np.std(right) == 0:
            return None
        return float(np.corrcoef(left, right)[0, 1])

    @staticmethod
    def analyze_temporal_patterns(
        data: np.ndarray, points_per_hour: int = 12,
        sample_nodes: Optional[Sequence[int]] = None, max_sample_nodes: int = 20,
    ) -> Dict[str, Any]:
        array = DataPreprocessor.ensure_spatiotemporal_shape(data, False)
        values, aggregate = array[..., 0], array[..., 0].mean(1)
        periods = {"hour": points_per_hour, "day": 24 * points_per_hour,
                   "week": 7 * 24 * points_per_hour}
        nodes = (np.asarray(sample_nodes, int) if sample_nodes is not None else
                 np.linspace(0, values.shape[1] - 1, min(max_sample_nodes, values.shape[1]), dtype=int))
        summary = {}
        for name, lag in periods.items():
            correlations = [DataAnalyzer._lag_correlation(values[:, node], lag) for node in nodes]
            finite = np.asarray([item for item in correlations if item is not None])
            summary[name] = {"mean_correlation": float(finite.mean()) if finite.size else None,
                             "median_correlation": float(np.median(finite)) if finite.size else None,
                             "strong_node_ratio": float(np.mean(finite >= .5)) if finite.size else 0,
                             "sampled_nodes": nodes.tolist()}
        spectrum = np.abs(np.fft.rfft(aggregate - aggregate.mean()))
        frequencies = np.fft.rfftfreq(len(aggregate))
        order = np.argsort(spectrum[1:])[-5:][::-1] + 1 if len(spectrum) > 1 else []
        return {"candidate_periods": periods,
                "aggregate_autocorrelation": {name: DataAnalyzer._lag_correlation(aggregate, lag)
                                              for name, lag in periods.items()},
                "dominant_periods": [float(1 / frequencies[i]) for i in order if frequencies[i] > 0],
                "node_summary": summary}

    @staticmethod
    def analyze_trends(data: np.ndarray, eps: float = 1e-6, top_k: int = 10) -> Dict[str, Any]:
        array = DataPreprocessor.ensure_spatiotemporal_shape(data, False)
        time = np.arange(len(array), dtype=float)
        centered = time - time.mean()
        denominator = np.sum(centered**2)
        if denominator == 0:
            raise ValueError("At least two time steps are required for trend analysis")
        slopes = np.tensordot(centered, array, axes=(0, 0)) / denominator
        strength = np.abs(slopes) / np.maximum(array.std(0), eps)
        primary = slopes[:, 0]
        aggregate_slope = float(np.dot(centered, array.mean(axis=(1, 2))) / denominator)
        k = min(max(top_k, 1), array.shape[1])
        return {"aggregate_slope": aggregate_slope,
                "aggregate_direction": "increasing" if aggregate_slope > eps else "decreasing" if aggregate_slope < -eps else "stable",
                "node_slopes": slopes, "node_trend_strength": strength,
                "increasing_node_ratio": float(np.mean(primary > eps)),
                "decreasing_node_ratio": float(np.mean(primary < -eps)),
                "stable_node_ratio": float(np.mean(np.abs(primary) <= eps)),
                "strongest_trend_nodes": np.argsort(strength[:, 0])[-k:][::-1].tolist()}

    @staticmethod
    def check_stationarity(
        data: np.ndarray, mode: str = "aggregate",
        sample_nodes: Optional[Sequence[int]] = None, significance: float = .05,
    ) -> Dict[str, Any]:
        if mode not in {"aggregate", "sample", "all"}:
            raise ValueError(f"Unknown stationarity mode: {mode}")
        try:
            from statsmodels.tsa.stattools import adfuller
        except ImportError:
            return {"mode": mode, "error": "statsmodels unavailable"}
        array = DataPreprocessor.ensure_spatiotemporal_shape(data, False)
        def run(series: np.ndarray) -> Dict[str, Any]:
            if len(series) < 10 or np.std(series) == 0:
                return {"is_stationary": None, "error": "insufficient or constant data"}
            try:
                value = adfuller(series)
                return {"is_stationary": bool(value[1] < significance),
                        "p_value": float(value[1]), "test_statistic": float(value[0]),
                        "critical_values": {key: float(item) for key, item in value[4].items()}}
            except Exception as exc:
                return {"is_stationary": None, "error": str(exc)}
        response: Dict[str, Any] = {"mode": mode, "aggregate": run(array.mean(axis=(1, 2)))}
        if mode != "aggregate":
            nodes = (np.arange(array.shape[1]) if mode == "all" else
                     np.asarray(sample_nodes, int) if sample_nodes is not None else
                     np.linspace(0, array.shape[1] - 1, min(20, array.shape[1]), dtype=int))
            results = {str(node): run(array[:, node, 0]) for node in nodes}
            valid = [item["is_stationary"] for item in results.values() if item.get("is_stationary") is not None]
            response.update({"nodes": results,
                             "stationary_node_ratio": float(np.mean(valid)) if valid else None})
        return response

    @staticmethod
    def analyze_spatial_dependency(
        data: np.ndarray, adjacency: np.ndarray, feature_index: int = 0,
        max_non_edge_pairs: int = 5000, random_seed: int = 42,
    ) -> Dict[str, Any]:
        array = DataPreprocessor.ensure_spatiotemporal_shape(data, False)
        matrix = np.asarray(adjacency)
        if matrix.shape != (array.shape[1], array.shape[1]):
            raise ValueError("Adjacency does not match node dimension")
        edge_mask = matrix != 0
        np.fill_diagonal(edge_mask, False)
        if not edge_mask.any():
            return {"available": False, "reason": "graph has no edges", "graph_density": 0}
        correlations = np.corrcoef(array[..., feature_index].T)
        edge_values = correlations[edge_mask & np.isfinite(correlations)]
        candidates = np.argwhere((~edge_mask) & (~np.eye(len(matrix), dtype=bool)))
        if len(candidates) > max_non_edge_pairs:
            rng = np.random.default_rng(random_seed)
            candidates = candidates[rng.choice(len(candidates), max_non_edge_pairs, replace=False)]
        non_edges = correlations[candidates[:, 0], candidates[:, 1]]
        non_edges = non_edges[np.isfinite(non_edges)]
        edge_mean = float(edge_values.mean()) if edge_values.size else None
        non_mean = float(non_edges.mean()) if non_edges.size else None
        return {"available": True, "adjacent_mean_correlation": edge_mean,
                "non_adjacent_mean_correlation": non_mean,
                "correlation_gap": edge_mean - non_mean if edge_mean is not None and non_mean is not None else None,
                "negative_edge_ratio": float(np.mean(edge_values < 0)) if edge_values.size else None,
                "graph_density": float(edge_mask.sum() / edge_mask.size),
                "edge_pair_count": int(edge_mask.sum()),
                "sampled_non_edge_pair_count": int(len(non_edges)),
                "zero_in_degree_nodes": np.flatnonzero(edge_mask.sum(0) == 0).tolist(),
                "zero_out_degree_nodes": np.flatnonzero(edge_mask.sum(1) == 0).tolist()}

    @staticmethod
    def generate_analysis_report(
        data: np.ndarray, adjacency: np.ndarray, missing_mask: Optional[np.ndarray],
        config: Mapping[str, Any],
    ) -> Dict[str, Any]:
        top_k = int(config.get("top_k", 10))
        report = {
            "basic_stats": DataAnalyzer.get_basic_stats(data, config.get("feature_names"), top_k),
            "temporal_patterns": DataAnalyzer.analyze_temporal_patterns(
                data, int(config.get("points_per_hour", 12)),
                max_sample_nodes=int(config.get("max_sample_nodes", 20))),
            "trends": DataAnalyzer.analyze_trends(data, top_k=top_k),
            "stationarity": DataAnalyzer.check_stationarity(
                data, str(config.get("stationarity_mode", "aggregate"))),
            "spatial_dependency": DataAnalyzer.analyze_spatial_dependency(data, adjacency),
        }
        if missing_mask is not None:
            report["missing_patterns"] = DataAnalyzer.analyze_missing_patterns(missing_mask, top_k)
        return _json_safe(report)


class ASTGCNDataAdapter:
    """Convert public windows to ASTGCN ``[S,N,F,T]`` inputs."""

    @staticmethod
    def transform_split(split: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        required = {"week", "day", "recent", "target", "target_indices"}
        missing = required - set(split)
        if missing:
            raise KeyError(f"ASTGCN split missing {sorted(missing)}")
        target = np.asarray(split["target"])
        if target.ndim != 4 or target.shape[-1] != 1:
            raise ValueError(f"ASTGCN target must be [S,H,N,1], got {target.shape}")
        return {"week": np.asarray(split["week"]).transpose(0, 2, 3, 1),
                "day": np.asarray(split["day"]).transpose(0, 2, 3, 1),
                "recent": np.asarray(split["recent"]).transpose(0, 2, 3, 1),
                "target": target[..., 0].transpose(0, 2, 1),
                "target_indices": np.asarray(split["target_indices"])}


DEFAULT_SPATIOTEMPORAL_CONFIG: Dict[str, Any] = {
    "dataset": {"name": "PEMS08", "signal_path": None, "signal_key": "data",
                "graph_path": None, "num_nodes": 170, "raw_num_features": 3,
                "points_per_hour": 12, "frequency_minutes": 5},
    "features": {"input_indices": [0], "target_indices": [0],
                 "input_names": ["flow"], "target_names": ["flow"]},
    "cleaning": {"missing_strategy": "temporal_interpolate", "null_value": None,
                 "missing_fallback": "zero", "min_value": 0.0, "max_value": None,
                 "invalid_strategy": "temporal_interpolate"},
    "graph": {"required": False, "from_column": "from", "to_column": "to",
              "weight_column": "cost", "adjacency_mode": "binary", "directed": True,
              "add_self_loop": False, "normalization": "none", "aggregation": "max"},
    "split": {"train_ratio": .6, "val_ratio": .2, "test_ratio": .2,
              "basis": "target_time", "target_policy": "full_target_inside"},
    "window": {"mode": "sliding", "input_length": 12, "horizon": 12, "stride": 1},
    "normalization": {"mode": "canonical", "method": "standard", "scope": "global",
                      "eps": 1e-6, "normalize_target": True},
    "analysis": {"enabled": True, "stationarity_mode": "aggregate",
                 "max_sample_nodes": 20, "top_k": 10},
    "output": {"directory": "data/processed/PEMS08", "save_analysis": True,
               "overwrite": False},
}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    result = {key: _deep_merge(value, {}) if isinstance(value, Mapping) else value
              for key, value in base.items()}
    for key, value in override.items():
        result[key] = (_deep_merge(result[key], value)
                       if isinstance(value, Mapping) and isinstance(result.get(key), Mapping)
                       else value)
    return result


def _require_valid(label: str, validation: Mapping[str, Any]) -> None:
    if not validation.get("is_valid", False):
        raise ValueError(f"{label} validation failed: {validation.get('errors', [])}")


def _replace_targets(
    windows: Union[WindowData, ASTGCNWindowData], target_data: np.ndarray,
    horizon: int, feature_positions: Sequence[int],
) -> None:
    targets = np.stack([target_data[start:start + horizon, :, feature_positions]
                        for start in windows.target_indices])
    if isinstance(windows, WindowData):
        windows.y = targets
    else:
        windows.target = targets


def _fit_legacy_scalers(
    splits: DatasetSplits, method: str, eps: float
) -> Dict[str, ScalerState]:
    if method not in {"standard", "none"}:
        raise ValueError("astgcn_legacy supports standard or none")
    scalers = {}
    for field in ("week", "day", "recent"):
        train = np.asarray(splits.train[field], np.float32)
        if method == "none":
            mean, std, zero_count = (np.zeros((1, *train.shape[1:]), np.float32),
                                     np.ones((1, *train.shape[1:]), np.float32), 0)
        else:
            mean = train.mean(0, keepdims=True)
            raw_std = train.std(0, keepdims=True)
            zero_mask = raw_std < eps
            zero_count = int(zero_mask.sum())
            std = np.where(zero_mask, 1, raw_std)
        state = ScalerState(np.asarray(mean, np.float32), np.asarray(std, np.float32),
                            method, "legacy_sample_axis", "train", eps, zero_count)
        scalers[field] = state
        for split_name in ("train", "val", "test"):
            split = getattr(splits, split_name)
            split[field] = DataPreprocessor.transform(split[field], state)
    return scalers


def prepare_spatiotemporal_dataset(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Build, validate, save, and summarize a spatio-temporal dataset."""
    cfg = _deep_merge(DEFAULT_SPATIOTEMPORAL_CONFIG, config)
    dataset_cfg, feature_cfg = cfg["dataset"], cfg["features"]
    cleaning_cfg, graph_cfg = cfg["cleaning"], cfg["graph"]
    split_cfg, window_cfg = cfg["split"], cfg["window"]
    norm_cfg, analysis_cfg, output_cfg = cfg["normalization"], cfg["analysis"], cfg["output"]
    if not dataset_cfg.get("signal_path"):
        raise ValueError("dataset.signal_path is required")
    loader_config = {**dataset_cfg,
                     "from_column": graph_cfg.get("from_column", "from"),
                     "to_column": graph_cfg.get("to_column", "to"),
                     "weight_column": graph_cfg.get("weight_column", "cost"),
                     "strict_weight": graph_cfg.get("strict_weight", True)}
    raw = DataLoader.load_raw_dataset(dataset_cfg["signal_path"], dataset_cfg.get("graph_path"),
                                      loader_config, bool(graph_cfg.get("required", False)))
    nodes = int(dataset_cfg.get("num_nodes", raw.signals.shape[1]))
    raw_validation = DataValidator.validate_raw_signals(
        raw.signals, nodes, dataset_cfg.get("raw_num_features"))
    _require_valid("raw signals", raw_validation)
    if raw.metadata["graph_available"]:
        edge_validation = DataValidator.validate_graph_edges(raw.edge_index, raw.edge_weight, nodes)
        _require_valid("graph edges", edge_validation)
    else:
        edge_validation = {"is_valid": True, "errors": [],
                           "warnings": ["graph unavailable"], "info": {"edge_count": 0}}

    input_indices = [int(item) for item in feature_cfg.get("input_indices", [0])]
    target_indices = [int(item) for item in feature_cfg.get("target_indices", [0])]
    missing_targets = [item for item in target_indices if item not in input_indices]
    if missing_targets:
        raise ValueError(f"Target features must be input features; missing {missing_targets}")
    target_positions = [input_indices.index(item) for item in target_indices]
    selected = DataPreprocessor.cast_dtype(
        DataPreprocessor.select_features(raw.signals, input_indices))
    selected_validation = DataValidator.validate_selected_features(selected, nodes, len(input_indices))
    _require_valid("selected features", selected_validation)
    clean, original_mask = DataPreprocessor.handle_missing_values(
        selected, str(cleaning_cfg.get("missing_strategy", "temporal_interpolate")),
        cleaning_cfg.get("null_value"), str(cleaning_cfg.get("missing_fallback", "zero")))
    if len(clean) != len(selected) and window_cfg.get("mode") == "astgcn":
        raise ValueError("drop_timestep is incompatible with ASTGCN calendar offsets")
    invalid = DataPreprocessor.detect_invalid_values(
        clean, cleaning_cfg.get("min_value", 0), cleaning_cfg.get("max_value"))
    clean = DataPreprocessor.handle_invalid_values(
        clean, invalid["combined"], str(cleaning_cfg.get("invalid_strategy", "temporal_interpolate")),
        cleaning_cfg.get("min_value", 0), cleaning_cfg.get("max_value"),
        str(cleaning_cfg.get("missing_fallback", "zero")))
    if not np.isfinite(clean).all():
        raise ValueError("Cleaning left NaN or Inf")

    adjacency = DataPreprocessor.build_adjacency_matrix(
        raw.edge_index, raw.edge_weight, nodes, str(graph_cfg.get("adjacency_mode", "binary")),
        bool(graph_cfg.get("directed", True)), bool(graph_cfg.get("add_self_loop", False)),
        graph_cfg.get("sigma"), graph_cfg.get("threshold"),
        str(graph_cfg.get("aggregation", "max")))
    adjacency = DataPreprocessor.normalize_adjacency(
        adjacency, str(graph_cfg.get("normalization", "none")))
    adjacency_validation = DataValidator.validate_adjacency(
        adjacency, nodes, bool(graph_cfg.get("require_symmetric", False)))
    _require_valid("adjacency", adjacency_validation)
    graph = GraphData(raw.edge_index, raw.edge_weight, adjacency,
                      {"available": raw.metadata["graph_available"], **graph_cfg})

    analysis_parameters = {**analysis_cfg,
                           "points_per_hour": dataset_cfg.get("points_per_hour", 12),
                           "feature_names": feature_cfg.get("input_names")}
    report_mask = original_mask if original_mask.shape == clean.shape else np.zeros(clean.shape, bool)
    analysis = (DataAnalyzer.generate_analysis_report(clean, adjacency, report_mask, analysis_parameters)
                if analysis_cfg.get("enabled", True) else {})
    split_validation = DataValidator.validate_split_config(
        float(split_cfg["train_ratio"]), float(split_cfg["val_ratio"]),
        float(split_cfg["test_ratio"]))
    _require_valid("split configuration", split_validation)
    boundaries = DataSplitter.compute_split_boundaries(
        len(clean), float(split_cfg["train_ratio"]), float(split_cfg["val_ratio"]),
        float(split_cfg["test_ratio"]))
    horizon = int(window_cfg.get("horizon", 12))
    window_mode = str(window_cfg.get("mode", "sliding"))
    normalization_mode = str(norm_cfg.get("mode", "canonical"))
    method, scope, eps = str(norm_cfg.get("method", "standard")), str(norm_cfg.get("scope", "global")), float(norm_cfg.get("eps", 1e-6))

    if normalization_mode == "canonical":
        scaler: Union[ScalerState, Dict[str, ScalerState]] = DataPreprocessor.fit_scaler(
            clean[:boundaries["train_end"]], method, scope, eps)
        scaler_validation = DataValidator.validate_scaler(scaler, tuple(clean.shape))
        _require_valid("scaler", scaler_validation)
        normalized = DataPreprocessor.transform(clean, scaler)
        if window_mode == "sliding":
            windows: Union[WindowData, ASTGCNWindowData] = DataSplitter.create_sliding_windows(
                normalized, int(window_cfg.get("input_length", 12)), horizon,
                int(window_cfg.get("stride", 1)), target_positions)
            window_validation = DataValidator.validate_windows(
                windows, int(window_cfg.get("input_length", 12)), horizon, nodes,
                len(input_indices), len(target_indices))
        elif window_mode == "astgcn":
            windows = DataSplitter.create_astgcn_windows(
                normalized, int(window_cfg.get("num_weeks", 1)),
                int(window_cfg.get("num_days", 1)), int(window_cfg.get("num_hours", 3)),
                horizon, int(window_cfg.get("points_per_hour", dataset_cfg.get("points_per_hour", 12))),
                target_positions)
            window_validation = DataValidator.validate_astgcn_windows(
                windows, int(window_cfg.get("num_weeks", 1)), int(window_cfg.get("num_days", 1)),
                int(window_cfg.get("num_hours", 3)), horizon, nodes, len(input_indices),
                len(target_indices))
        else:
            raise ValueError(f"Unknown window mode: {window_mode}")
        _require_valid("windows", window_validation)
        if not bool(norm_cfg.get("normalize_target", True)):
            _replace_targets(windows, clean, horizon, target_positions)
        splits = DataSplitter.split_by_target_time(
            windows, boundaries["train_end"], boundaries["val_end"], horizon,
            str(split_cfg.get("target_policy", "full_target_inside")))
    elif normalization_mode == "astgcn_legacy":
        if window_mode != "astgcn":
            raise ValueError("astgcn_legacy requires ASTGCN windows")
        windows = DataSplitter.create_astgcn_windows(
            clean, int(window_cfg.get("num_weeks", 1)), int(window_cfg.get("num_days", 1)),
            int(window_cfg.get("num_hours", 3)), horizon,
            int(window_cfg.get("points_per_hour", dataset_cfg.get("points_per_hour", 12))),
            target_positions)
        window_validation = DataValidator.validate_astgcn_windows(
            windows, int(window_cfg.get("num_weeks", 1)), int(window_cfg.get("num_days", 1)),
            int(window_cfg.get("num_hours", 3)), horizon, nodes, len(input_indices), len(target_indices))
        _require_valid("windows", window_validation)
        splits = DataSplitter.split_by_sample_ratio_legacy(
            windows, float(split_cfg["train_ratio"]), float(split_cfg["val_ratio"]))
        scaler = _fit_legacy_scalers(splits, method, eps)
        scaler_validation = {name: DataValidator.validate_scaler(state, tuple(splits.train[name].shape))
                             for name, state in scaler.items()}
        for name, validation in scaler_validation.items():
            _require_valid(f"{name} scaler", validation)
    else:
        raise ValueError(f"Unknown normalization mode: {normalization_mode}")

    splits_validation = DataValidator.validate_splits(splits, window_mode)
    _require_valid("splits", splits_validation)
    metadata = {**raw.metadata, "raw_shape": list(raw.signals.shape),
                "selected_shape": list(clean.shape), "selected_input_indices": input_indices,
                "selected_target_indices": target_indices,
                "input_feature_names": feature_cfg.get("input_names"),
                "target_feature_names": feature_cfg.get("target_names"),
                "split_ratios": {name: float(split_cfg[f"{name}_ratio"])
                                 for name in ("train", "val", "test")},
                "split_boundaries": boundaries,
                "split_target_policy": split_cfg.get("target_policy"),
                "window_mode": window_mode, "window_config": dict(window_cfg),
                "normalization_mode": normalization_mode,
                "normalize_target": bool(norm_cfg.get("normalize_target", True)),
                "graph_config": dict(graph_cfg), "missing_count": int(original_mask.sum()),
                "invalid_count_after_missing_handling": int(invalid["combined"].sum()),
                "sample_counts": {name: int(len(getattr(splits, name)["target_indices"]))
                                  for name in ("train", "val", "test")},
                "created_at": datetime.now(timezone.utc).isoformat(),
                "data_protocol": "signals=[T,N,F], windows=[S,T,N,F]"}
    output = Path(output_cfg.get("directory", "data/processed/PEMS08")).expanduser()
    DataSplitter.save_prepared_splits(
        output, splits, graph, scaler, metadata,
        analysis if output_cfg.get("save_analysis", True) else None,
        bool(output_cfg.get("overwrite", False)))
    return {"output_directory": str(output), "metadata": metadata, "analysis": analysis,
            "validation": {"raw_signals": raw_validation, "graph_edges": edge_validation,
                           "selected_features": selected_validation,
                           "adjacency": adjacency_validation, "windows": window_validation,
                           "splits": splits_validation}}


def load_prepared_spatiotemporal_dataset(
    directory: Union[str, Path], validate: bool = True, require_graph: bool = False
) -> Dict[str, Any]:
    """Load saved files without refitting or rebuilding windows."""
    package = DataLoader.load_prepared_dataset(directory)
    if require_graph and not package["metadata"].get("graph_available", False):
        raise ValueError("Prepared dataset has no real road graph")
    if not validate:
        return package
    mode = package["metadata"]["window_mode"]
    splits = DatasetSplits(package["train"], package["val"], package["test"])
    split_validation = DataValidator.validate_splits(splits, mode)
    _require_valid("loaded splits", split_validation)
    adjacency_validation = DataValidator.validate_adjacency(
        package["graph"]["adjacency"], int(package["metadata"]["selected_shape"][1]))
    _require_valid("loaded adjacency", adjacency_validation)
    scaler_validations = {}
    for name, state_meta in package["metadata"].get("scalers", {}).items():
        prefix = "" if name == "canonical" else f"{name}_"
        mean_key, std_key = f"{prefix}mean", f"{prefix}std"
        if mean_key not in package["scaler"] or std_key not in package["scaler"]:
            raise KeyError(f"Scaler missing {mean_key} or {std_key}")
        state = ScalerState(package["scaler"][mean_key], package["scaler"][std_key],
                            state_meta["method"], state_meta["scope"], state_meta["fit_split"],
                            float(state_meta["eps"]), int(state_meta.get("zero_variance_count", 0)))
        field = ("x" if name == "canonical" and mode == "sliding"
                 else "recent" if name == "canonical" else name)
        validation = DataValidator.validate_scaler(state, tuple(package["train"][field].shape))
        _require_valid(f"loaded {name} scaler", validation)
        scaler_validations[name] = validation
    package["validation"] = {"splits": split_validation,
                             "adjacency": adjacency_validation,
                             "scalers": scaler_validations}
    return package
