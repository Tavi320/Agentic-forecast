from pathlib import Path

import numpy as np

from utils.data_utils import (
    ASTGCNDataAdapter,
    DataLoader,
    DataPreprocessor,
    DataSplitter,
    DatasetSplits,
    load_prepared_spatiotemporal_dataset,
    prepare_spatiotemporal_dataset,
)


def test_local_pems08_shape_and_flow_selection():
    signal_path = Path(__file__).resolve().parents[3] / "pems08" / "pems08.npz"
    data = DataLoader.load_signal_npz(signal_path)
    assert data.shape == (17856, 170, 3)
    flow = DataPreprocessor.select_features(data, [0])
    assert flow.shape == (17856, 170, 1)


def test_zero_is_not_missing_by_default():
    data = np.array([[[0.0]], [[1.0]], [[np.nan]]], dtype=np.float32)
    mask = DataPreprocessor.build_missing_mask(data)
    assert not mask[0, 0, 0]
    assert mask[2, 0, 0]


def test_missing_interpolation_is_per_node_and_time_axis():
    data = np.array(
        [
            [[0.0], [10.0]],
            [[np.nan], [20.0]],
            [[2.0], [30.0]],
        ],
        dtype=np.float32,
    )
    clean, original_mask = DataPreprocessor.handle_missing_values(data)
    assert original_mask.sum() == 1
    assert clean[1, 0, 0] == 1.0
    np.testing.assert_array_equal(clean[:, 1, 0], [10.0, 20.0, 30.0])


def test_scaler_uses_supplied_train_data_and_round_trips():
    train = np.arange(24, dtype=np.float32).reshape(6, 4, 1)
    complete = np.concatenate([train, np.full((2, 4, 1), 1000.0, dtype=np.float32)])
    scaler = DataPreprocessor.fit_scaler(train, method="standard", scope="global")
    assert scaler.mean.item() == np.mean(train)
    assert scaler.mean.item() != np.mean(complete)
    restored = DataPreprocessor.inverse_transform(
        DataPreprocessor.transform(complete, scaler), scaler
    )
    np.testing.assert_allclose(restored, complete, rtol=1e-5, atol=1e-4)


def test_binary_directed_adjacency_does_not_add_reverse_edges():
    edges = np.array([[0, 1], [1, 2]], dtype=np.int64)
    adjacency = DataPreprocessor.build_adjacency_matrix(
        edges, None, num_nodes=3, mode="binary", directed=True
    )
    assert adjacency[0, 1] == 1
    assert adjacency[1, 2] == 1
    assert adjacency[1, 0] == 0
    assert adjacency[2, 1] == 0


def test_sliding_windows_and_strict_target_split():
    data = np.arange(80 * 4, dtype=np.float32).reshape(80, 4, 1)
    windows = DataSplitter.create_sliding_windows(data, input_length=12, horizon=3)
    assert windows.x.shape == (66, 12, 4, 1)
    assert windows.y.shape == (66, 3, 4, 1)
    splits = DataSplitter.split_by_target_time(
        windows, train_end=48, val_end=64, horizon=3, target_policy="full_target_inside"
    )
    assert splits.train["target_indices"].max() + 3 <= 48
    assert splits.val["target_indices"].min() >= 48
    assert splits.val["target_indices"].max() + 3 <= 64
    assert splits.test["target_indices"].min() >= 64


def test_astgcn_window_shapes_and_adapter():
    data = np.arange(2050 * 2, dtype=np.float32).reshape(2050, 2, 1)
    windows = DataSplitter.create_astgcn_windows(
        data,
        num_weeks=1,
        num_days=1,
        num_hours=3,
        horizon=12,
        points_per_hour=12,
    )
    assert windows.target_indices[0] == 2016
    assert windows.week.shape[1:] == (12, 2, 1)
    assert windows.day.shape[1:] == (12, 2, 1)
    assert windows.recent.shape[1:] == (36, 2, 1)
    assert windows.target.shape[1:] == (12, 2, 1)
    split = {
        "week": windows.week,
        "day": windows.day,
        "recent": windows.recent,
        "target": windows.target,
        "target_indices": windows.target_indices,
    }
    adapted = ASTGCNDataAdapter.transform_split(split)
    assert adapted["week"].shape[1:] == (2, 1, 12)
    assert adapted["recent"].shape[1:] == (2, 1, 36)
    assert adapted["target"].shape[1:] == (2, 12)


def test_pipeline_save_and_reload_round_trip(tmp_path):
    rng = np.random.default_rng(7)
    signals = rng.uniform(0, 100, size=(120, 4, 3)).astype(np.float32)
    signal_path = tmp_path / "signals.npz"
    np.savez_compressed(signal_path, data=signals)
    graph_path = tmp_path / "distance.csv"
    graph_path.write_text("from,to,cost\n0,1,1.0\n1,2,2.0\n2,3,3.0\n", encoding="utf-8")
    output = tmp_path / "prepared"
    result = prepare_spatiotemporal_dataset(
        {
            "dataset": {
                "name": "synthetic",
                "signal_path": str(signal_path),
                "graph_path": str(graph_path),
                "num_nodes": 4,
                "raw_num_features": 3,
            },
            "features": {"input_indices": [0], "target_indices": [0]},
            "graph": {"required": True},
            "window": {"mode": "sliding", "input_length": 12, "horizon": 6},
            "analysis": {"enabled": False},
            "output": {"directory": str(output), "overwrite": False},
        }
    )
    assert result["metadata"]["selected_shape"] == [120, 4, 1]
    loaded = load_prepared_spatiotemporal_dataset(output)
    assert loaded["train"]["x"].shape[1:] == (12, 4, 1)
    assert loaded["train"]["y"].shape[1:] == (6, 4, 1)
    assert loaded["graph"]["adjacency"].shape == (4, 4)
    assert loaded["metadata"]["graph_available"] is True


def test_astgcn_legacy_scaler_matches_official_sample_axis(tmp_path):
    rng = np.random.default_rng(8)
    signals = rng.uniform(0, 100, size=(2050, 2, 3)).astype(np.float32)
    signal_path = tmp_path / "signals.npz"
    np.savez_compressed(signal_path, data=signals)
    graph_path = tmp_path / "distance.csv"
    graph_path.write_text("from,to,cost\n0,1,1.0\n", encoding="utf-8")
    output = tmp_path / "prepared_legacy"
    prepare_spatiotemporal_dataset(
        {
            "dataset": {
                "name": "synthetic",
                "signal_path": str(signal_path),
                "graph_path": str(graph_path),
                "num_nodes": 2,
                "raw_num_features": 3,
            },
            "features": {"input_indices": [0], "target_indices": [0]},
            "graph": {"required": True},
            "window": {
                "mode": "astgcn",
                "num_weeks": 1,
                "num_days": 1,
                "num_hours": 3,
                "horizon": 12,
                "points_per_hour": 12,
            },
            "normalization": {
                "mode": "astgcn_legacy",
                "method": "standard",
                "normalize_target": False,
            },
            "analysis": {"enabled": False},
            "output": {"directory": str(output)},
        }
    )
    loaded = load_prepared_spatiotemporal_dataset(output)
    assert loaded["scaler"]["week_mean"].shape == (1, 12, 2, 1)
    assert loaded["scaler"]["day_mean"].shape == (1, 12, 2, 1)
    assert loaded["scaler"]["recent_mean"].shape == (1, 36, 2, 1)
    assert loaded["metadata"]["normalize_target"] is False
