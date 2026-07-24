"""Train/validate candidates and evaluate test only after final selection."""

from __future__ import annotations

import json
import logging
import random
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Union

import numpy as np

from models.registry import MODEL_CATALOG, available_model_catalog, get_model_class
from utils.data_utils import load_prepared_spatiotemporal_dataset


logger = logging.getLogger(__name__)


class ExecutorAgent:
    """Execute validated Planner plans without leaking test into the loop."""

    def __init__(self, config: Optional[dict] = None):
        self.config = config or {}
        self.executor_config = self.config.get("executor", {})

    def train_validate(
        self,
        prepared_data: Union[str, Path, Mapping[str, Any]],
        plan: Mapping[str, Any],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Train on train and evaluate validation; never create a test loader."""
        torch, nn, loader_class, dataset_class = self._torch_components()
        prepared = self._load_prepared(prepared_data)
        model_id, model_params, training_params = self._validate_contract(
            prepared, plan, required_splits=("train", "val")
        )
        seed = int(training_params["seed"])
        self._set_seed(seed, torch)
        device = self._resolve_device(torch)
        adjacency = self._normalized_adjacency(prepared, torch, device)
        train_loader = self._make_loader(
            prepared["train"],
            training_params,
            torch,
            loader_class,
            dataset_class,
            shuffle=True,
        )
        val_loader = self._make_loader(
            prepared["val"],
            training_params,
            torch,
            loader_class,
            dataset_class,
            shuffle=False,
        )
        model, init_params = self._build_model(
            prepared, model_id, model_params, adjacency, device
        )
        logger.info(
            "Executor candidate: model=%s device=%s epochs=%d batch_size=%d",
            model_id,
            device,
            int(training_params["epochs"]),
            int(training_params["batch_size"]),
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(training_params["learning_rate"]),
            weight_decay=float(training_params["weight_decay"]),
        )
        # Optimize and select checkpoints for the same error family used by Critic.
        criterion = nn.L1Loss()
        best_state = deepcopy(model.state_dict())
        best_epoch = 0
        best_val_loss = float("inf")
        best_val_mae = float("inf")
        stale_epochs = 0
        history = []
        epochs = int(training_params["epochs"])
        patience = int(training_params["early_stopping_patience"])
        for epoch in range(1, epochs + 1):
            train_loss = self._train_epoch(
                model, train_loader, optimizer, criterion, device
            )
            normalized_prediction, normalized_target = self._predict(
                model, val_loader, device, torch
            )
            val_loss = float(np.mean(np.abs(normalized_prediction - normalized_target)))
            raw_prediction = self._inverse_target(normalized_prediction, prepared)
            raw_target = self._inverse_target(normalized_target, prepared)
            val_mae = self._metrics(raw_prediction, raw_target)["mae"]
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_mae": val_mae,
                }
            )
            logger.info(
                "Epoch %d/%d train_l1=%.6f val_l1=%.6f val_mae=%.6f",
                epoch,
                epochs,
                train_loss,
                val_loss,
                val_mae,
            )
            if np.isfinite(val_mae) and val_mae < best_val_mae - 1e-10:
                best_val_loss = val_loss
                best_val_mae = val_mae
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    logger.info(
                        "Early stopping at epoch %d; best epoch=%d val_mae=%.6f",
                        epoch,
                        best_epoch,
                        best_val_mae,
                    )
                    break
        model.load_state_dict(best_state)

        validation_prediction, validation_target = self._predict(
            model, val_loader, device, torch
        )
        validation_prediction = self._inverse_target(validation_prediction, prepared)
        validation_target = self._inverse_target(validation_target, prepared)
        validation_metrics = self._metrics(validation_prediction, validation_target)
        persistence_prediction = self._persistence_prediction(prepared, "val")
        validation_baselines = {
            "persistence": self._metrics(persistence_prediction, validation_target)
        }

        destination = Path(
            output_dir
            or self.executor_config.get("output_dir")
            or Path(self.config.get("output_dir", "results")) / "execution"
        )
        destination.mkdir(parents=True, exist_ok=True)
        checkpoint_path = destination / f"{model_id}_best.pt"
        torch.save(
            {
                "model_id": model_id,
                "model_state_dict": model.state_dict(),
                "model_init_params": {
                    key: value for key, value in init_params.items() if key != "adjacency"
                },
                "plan": dict(plan),
                "best_epoch": best_epoch,
                "best_val_mae": best_val_mae,
            },
            checkpoint_path,
        )
        validation_path = destination / f"{model_id}_validation_predictions.npz"
        np.savez_compressed(
            validation_path,
            prediction=validation_prediction.astype(np.float32),
            ground_truth=validation_target.astype(np.float32),
            persistence=persistence_prediction.astype(np.float32),
        )
        candidate = {
            "status": "validation_completed",
            "model_id": model_id,
            "plan": dict(plan),
            "model_params": model_params,
            "training_params": training_params,
            "device": str(device),
            "best_epoch": best_epoch,
            "epochs_ran": len(history),
            "best_val_loss": best_val_loss,
            "best_val_mae": best_val_mae,
            "validation_metrics": validation_metrics,
            "validation_baselines": validation_baselines,
            "validation_prediction_shape": list(validation_prediction.shape),
            "negative_prediction_ratio": float(
                np.mean(validation_prediction < 0)
            ),
            "checkpoint_path": str(checkpoint_path),
            "validation_prediction_path": str(validation_path),
            "training_history": history,
            "validation_prediction": validation_prediction,
            "validation_target": validation_target,
        }
        summary_path = destination / f"{model_id}_candidate.json"
        summary_path.write_text(
            json.dumps(
                {
                    key: value
                    for key, value in candidate.items()
                    if key not in {"validation_prediction", "validation_target"}
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        candidate["candidate_summary_path"] = str(summary_path)
        return candidate

    def evaluate_test(
        self,
        prepared_data: Union[str, Path, Mapping[str, Any]],
        candidate: Mapping[str, Any],
        output_dir: Optional[Union[str, Path]] = None,
        accepted: bool = True,
    ) -> Dict[str, Any]:
        """Load the selected validation checkpoint and evaluate test exactly once."""
        torch, _, loader_class, dataset_class = self._torch_components()
        prepared = self._load_prepared(prepared_data)
        plan = dict(candidate["plan"])
        model_id, model_params, training_params = self._validate_contract(
            prepared, plan, required_splits=("test",)
        )
        device = self._resolve_device(torch)
        adjacency = self._normalized_adjacency(prepared, torch, device)
        checkpoint_path = Path(str(candidate["checkpoint_path"]))
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Selected checkpoint not found: {checkpoint_path}")
        try:
            checkpoint = torch.load(
                checkpoint_path, map_location=device, weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(checkpoint_path, map_location=device)
        init_params = dict(checkpoint["model_init_params"])
        if MODEL_CATALOG[model_id]["requires_graph"]:
            init_params["adjacency"] = adjacency
        model = get_model_class(model_id)(**init_params).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        test_loader = self._make_loader(
            prepared["test"],
            training_params,
            torch,
            loader_class,
            dataset_class,
            shuffle=False,
        )
        test_prediction, test_target = self._predict(model, test_loader, device, torch)
        test_prediction = self._inverse_target(test_prediction, prepared)
        test_target = self._inverse_target(test_target, prepared)
        test_metrics = self._metrics(test_prediction, test_target)

        destination = Path(
            output_dir
            or self.executor_config.get("output_dir")
            or Path(self.config.get("output_dir", "results")) / "execution"
        )
        destination.mkdir(parents=True, exist_ok=True)
        prediction_path = destination / f"{model_id}_predictions.npz"
        np.savez_compressed(
            prediction_path,
            prediction=test_prediction.astype(np.float32),
            ground_truth=test_target.astype(np.float32),
        )
        summary = {
            "status": "completed" if accepted else "completed_but_rejected",
            "model_id": model_id,
            "model_params": model_params,
            "training_params": training_params,
            "device": str(device),
            "best_epoch": candidate.get("best_epoch"),
            "epochs_ran": candidate.get("epochs_ran"),
            "validation_metrics": candidate.get("validation_metrics", {}),
            "validation_baselines": candidate.get("validation_baselines", {}),
            "test_metrics": test_metrics,
            "prediction_shape": list(test_prediction.shape),
            "negative_prediction_ratio": float(np.mean(test_prediction < 0)),
            "checkpoint_path": str(checkpoint_path),
            "prediction_path": str(prediction_path),
        }
        summary_path = destination / f"{model_id}_execution.json"
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            **summary,
            "summary_path": str(summary_path),
            "prediction": test_prediction,
            "ground_truth": test_target,
            "training_history": list(candidate.get("training_history", [])),
        }

    def run(
        self,
        prepared_data: Union[str, Path, Mapping[str, Any]],
        plan: Mapping[str, Any],
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Backward-compatible one-shot train/validate/test execution."""
        destination = Path(output_dir) if output_dir else None
        candidate_dir = destination / "attempt_01" if destination else None
        candidate = self.train_validate(prepared_data, plan, candidate_dir)
        return self.evaluate_test(prepared_data, candidate, destination, accepted=True)

    @staticmethod
    def _torch_components() -> tuple[Any, Any, Any, Any]:
        try:
            import torch
            from torch import nn
            from torch.utils.data import DataLoader, TensorDataset
        except ImportError as exc:
            raise RuntimeError("ExecutorAgent requires PyTorch") from exc
        return torch, nn, DataLoader, TensorDataset

    @staticmethod
    def _load_prepared(
        prepared_data: Union[str, Path, Mapping[str, Any]]
    ) -> Dict[str, Any]:
        return (
            load_prepared_spatiotemporal_dataset(prepared_data)
            if isinstance(prepared_data, (str, Path))
            else dict(prepared_data)
        )

    def _validate_contract(
        self,
        prepared: Mapping[str, Any],
        plan: Mapping[str, Any],
        required_splits: Sequence[str] = ("train", "val", "test"),
    ) -> tuple[str, Dict[str, Any], Dict[str, Any]]:
        metadata = prepared["metadata"]
        if metadata.get("window_mode") != "sliding":
            raise ValueError("ExecutorAgent supports sliding prepared data only")
        if metadata.get("normalization_mode") != "canonical":
            raise ValueError("ExecutorAgent supports canonical normalization only")
        inputs = list(metadata.get("selected_input_indices", [0]))
        targets = list(metadata.get("selected_target_indices", [inputs[0]]))
        if len(targets) != 1 or targets[0] not in inputs:
            raise ValueError("ExecutorAgent requires one target included in input features")
        for split_name in required_splits:
            split = prepared[split_name]
            x, y = np.asarray(split["x"]), np.asarray(split["y"])
            if x.ndim != 4 or y.ndim != 4:
                raise ValueError(f"{split_name} must contain x/y [S,T,N,F]")
            if y.shape[-1] != 1:
                raise ValueError("ExecutorAgent supports exactly one target feature")
            if len(x) == 0 or len(y) == 0:
                raise ValueError(f"{split_name} is empty")
        model_id = str(plan.get("model_id") or "").lower()
        available = available_model_catalog(dict(metadata))
        if model_id not in available:
            raise ValueError(f"Plan model {model_id!r} is incompatible with prepared data")
        specification = MODEL_CATALOG[model_id]
        model_params = dict(plan.get("model_params", {}))
        unknown = set(model_params) - set(specification["allowed_params"])
        if unknown:
            raise ValueError(f"Unsupported model parameters: {sorted(unknown)}")
        for name, value in model_params.items():
            if value not in specification["allowed_params"][name]:
                raise ValueError(f"Invalid {model_id}.{name}: {value!r}")
        model_params = {**specification["default_params"], **model_params}
        training_params = dict(plan.get("training_params", {}))
        required = {
            "batch_size",
            "epochs",
            "learning_rate",
            "weight_decay",
            "early_stopping_patience",
            "num_workers",
            "seed",
        }
        missing = required - set(training_params)
        if missing:
            raise ValueError(f"Plan missing training parameters: {sorted(missing)}")
        hard_max_epochs = self.executor_config.get("max_epochs")
        if hard_max_epochs is not None and int(training_params["epochs"]) > int(
            hard_max_epochs
        ):
            raise ValueError(
                "Plan epochs exceed the hard executor.max_epochs limit: "
                f"{training_params['epochs']} > {hard_max_epochs}"
            )
        return model_id, model_params, training_params

    def _build_model(
        self,
        prepared: Mapping[str, Any],
        model_id: str,
        model_params: Mapping[str, Any],
        adjacency: Any,
        device: Any,
    ) -> tuple[Any, Dict[str, Any]]:
        train_x = np.asarray(prepared["train"]["x"])
        train_y = np.asarray(prepared["train"]["y"])
        init_params: Dict[str, Any] = {
            "lookback": int(train_x.shape[1]),
            "num_features": int(train_x.shape[3]),
            "horizon": int(train_y.shape[1]),
            **dict(model_params),
        }
        if MODEL_CATALOG[model_id]["requires_graph"]:
            init_params["adjacency"] = adjacency
        return get_model_class(model_id)(**init_params).to(device), init_params

    def _resolve_device(self, torch: Any) -> Any:
        requested = str(self.executor_config.get("device", "auto")).lower()
        if requested == "auto":
            if torch.cuda.is_available():
                requested = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                requested = "mps"
            else:
                requested = "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("executor.device=cuda but CUDA is unavailable")
        if requested == "mps" and not (
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ):
            raise RuntimeError("executor.device=mps but MPS is unavailable")
        return torch.device(requested)

    @staticmethod
    def _set_seed(seed: int, torch: Any) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _normalized_adjacency(
        prepared: Mapping[str, Any], torch: Any, device: Any
    ) -> Any:
        adjacency = np.asarray(prepared["graph"]["adjacency"], dtype=np.float32)
        adjacency = adjacency + np.eye(len(adjacency), dtype=np.float32)
        degree = adjacency.sum(axis=1)
        inverse_sqrt = np.zeros_like(degree)
        positive = degree > 0
        inverse_sqrt[positive] = degree[positive] ** -0.5
        normalized = inverse_sqrt[:, None] * adjacency * inverse_sqrt[None, :]
        return torch.as_tensor(normalized, dtype=torch.float32, device=device)

    @staticmethod
    def _make_loader(
        split: Mapping[str, Any],
        training_params: Mapping[str, Any],
        torch: Any,
        loader_class: Any,
        dataset_class: Any,
        shuffle: bool,
    ) -> Any:
        x = torch.as_tensor(np.asarray(split["x"]), dtype=torch.float32)
        y = torch.as_tensor(np.asarray(split["y"])[..., 0], dtype=torch.float32)
        return loader_class(
            dataset_class(x, y),
            batch_size=int(training_params["batch_size"]),
            shuffle=shuffle,
            num_workers=int(training_params["num_workers"]),
        )

    @staticmethod
    def _train_epoch(
        model: Any, loader: Any, optimizer: Any, criterion: Any, device: Any
    ) -> float:
        model.train()
        total, count = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = criterion(prediction, y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * len(x)
            count += len(x)
        return total / max(count, 1)

    @staticmethod
    def _loss(
        model: Any, loader: Any, criterion: Any, device: Any, torch: Any
    ) -> float:
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                loss = criterion(model(x), y)
                total += float(loss.detach().cpu()) * len(x)
                count += len(x)
        return total / max(count, 1)

    @staticmethod
    def _predict(
        model: Any, loader: Any, device: Any, torch: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        model.eval()
        predictions, targets = [], []
        with torch.no_grad():
            for x, y in loader:
                predictions.append(model(x.to(device)).detach().cpu().numpy())
                targets.append(y.numpy())
        return np.concatenate(predictions), np.concatenate(targets)

    @staticmethod
    def _inverse_target(
        values: np.ndarray, prepared: Mapping[str, Any]
    ) -> np.ndarray:
        metadata = prepared["metadata"]
        if not metadata.get("normalize_target", True):
            return np.asarray(values, dtype=np.float32)
        scaler_meta = metadata.get("scalers", {}).get("canonical", {})
        if scaler_meta.get("method") == "none":
            return np.asarray(values, dtype=np.float32)
        inputs = list(metadata.get("selected_input_indices", [0]))
        target = list(metadata.get("selected_target_indices", [inputs[0]]))[0]
        position = inputs.index(target)
        mean = np.asarray(prepared["scaler"]["mean"])[..., position]
        std = np.asarray(prepared["scaler"]["std"])[..., position]
        return (np.asarray(values) * std + mean).astype(np.float32)

    def _persistence_prediction(
        self, prepared: Mapping[str, Any], split_name: str
    ) -> np.ndarray:
        metadata = prepared["metadata"]
        inputs = list(metadata.get("selected_input_indices", [0]))
        target = list(metadata.get("selected_target_indices", [inputs[0]]))[0]
        position = inputs.index(target)
        split = prepared[split_name]
        last_value = np.asarray(split["x"][:, -1, :, position])
        horizon = int(np.asarray(split["y"]).shape[1])
        prediction = np.repeat(last_value[:, None, :], horizon, axis=1)
        return self._inverse_input_target(prediction, prepared)

    @staticmethod
    def _inverse_input_target(
        values: np.ndarray, prepared: Mapping[str, Any]
    ) -> np.ndarray:
        """Inverse the target channel taken from normalized model inputs."""
        metadata = prepared["metadata"]
        scaler_meta = metadata.get("scalers", {}).get("canonical", {})
        if scaler_meta.get("method") == "none":
            return np.asarray(values, dtype=np.float32)
        inputs = list(metadata.get("selected_input_indices", [0]))
        target = list(metadata.get("selected_target_indices", [inputs[0]]))[0]
        position = inputs.index(target)
        mean = np.asarray(prepared["scaler"]["mean"])[..., position]
        std = np.asarray(prepared["scaler"]["std"])[..., position]
        return (np.asarray(values) * std + mean).astype(np.float32)

    @staticmethod
    def _metrics(prediction: np.ndarray, target: np.ndarray) -> Dict[str, float]:
        prediction = np.asarray(prediction, dtype=float)
        target = np.asarray(target, dtype=float)
        error = prediction - target
        absolute_error = np.abs(error)
        nonzero = np.abs(target) > 1e-5
        mape = (
            float(np.mean(absolute_error[nonzero] / np.abs(target[nonzero])) * 100)
            if np.any(nonzero)
            else 0.0
        )
        target_sum = float(np.sum(np.abs(target)))
        smape_denominator = np.maximum(np.abs(prediction) + np.abs(target), 1e-5)
        centered = target - float(np.mean(target))
        total_variance = float(np.sum(np.square(centered)))
        return {
            "mae": float(np.mean(absolute_error)),
            "rmse": float(np.sqrt(np.mean(np.square(error)))),
            "mape": mape,
            "wape": float(np.sum(absolute_error) / target_sum * 100)
            if target_sum > 0
            else 0.0,
            "smape": float(np.mean(2 * absolute_error / smape_denominator) * 100),
            "r2": float(1 - np.sum(np.square(error)) / total_variance)
            if total_variance > 0
            else 0.0,
        }
