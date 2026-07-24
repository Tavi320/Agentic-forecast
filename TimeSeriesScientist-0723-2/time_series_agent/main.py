#!/usr/bin/env python3
"""Command-line entry point for PEMS08 spatio-temporal preprocessing."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from config.default_config import DEFAULT_CONFIG
from utils.data_utils import prepare_spatiotemporal_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signal", help="Path to pems08.npz")
    parser.add_argument("--graph", help="Path to distance.csv")
    parser.add_argument("--output", help="Prepared output directory")
    parser.add_argument("--window-mode", choices=("sliding", "astgcn"))
    parser.add_argument("--stride", type=int, help="Sliding-window stride")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-analysis", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = copy.deepcopy(DEFAULT_CONFIG)
    pipeline = config["spatiotemporal"]
    if args.signal:
        pipeline["dataset"]["signal_path"] = args.signal
    if args.graph:
        pipeline["dataset"]["graph_path"] = args.graph
        pipeline["graph"]["required"] = True
    if args.output:
        pipeline["output"]["directory"] = args.output
    if args.window_mode:
        pipeline["window"]["mode"] = args.window_mode
        if args.window_mode == "astgcn":
            pipeline["window"].update(
                {
                    "num_weeks": 1,
                    "num_days": 1,
                    "num_hours": 3,
                    "points_per_hour": 12,
                }
            )
    if args.stride is not None:
        pipeline["window"]["stride"] = args.stride
    if args.overwrite:
        pipeline["output"]["overwrite"] = True
    if args.no_analysis:
        pipeline["analysis"]["enabled"] = False

    result = prepare_spatiotemporal_dataset(pipeline)
    metadata = result.get("metadata", {})
    summary = {
        "output_directory": result.get("output_directory"),
        "raw_shape": metadata.get("raw_shape"),
        "selected_shape": metadata.get("selected_shape"),
        "window_mode": metadata.get("window_mode"),
        "sample_counts": metadata.get("sample_counts", {}),
        "graph_available": metadata.get("graph_available", False),
        "normalization_mode": metadata.get("normalization_mode"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Prepared files: {Path(result['output_directory']).resolve()}")


if __name__ == "__main__":
    main()
