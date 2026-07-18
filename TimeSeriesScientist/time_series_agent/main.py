#!/usr/bin/env python3
"""Command-line entry point for the time series forecasting workflow."""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from config.default_config import DEFAULT_CONFIG
from graph.agent_graph import TimeSeriesAgentGraph
from utils.llm_factory import get_api_key_env_name


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGENT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the TimeSeriesScientist workflow.")
    parser.add_argument(
        "--minimal",
        action="store_true",
        help="Run one small slice with LinearRegression only.",
    )
    parser.add_argument("--data-path", type=Path, help="CSV file containing date and target columns.")
    parser.add_argument("--output-dir", type=Path, help="Directory for experiment artifacts.")
    parser.add_argument("--num-slices", type=int, help="Number of validation/test slices.")
    parser.add_argument("--input-length", type=int, help="History length for each slice.")
    parser.add_argument("--horizon", type=int, help="Forecast horizon for each slice.")
    parser.add_argument("--k-models", type=int, help="Number of models retained after validation.")
    parser.add_argument("--n-candidates", type=int, help="Number of models requested from the LLM.")
    parser.add_argument(
        "--models",
        help="Comma-separated model names. Example: LinearRegression,ARIMA",
    )
    parser.add_argument("--llm-model", help="Model name. Defaults to the project configuration.")
    parser.add_argument(
        "--llm-provider",
        choices=["zhipu", "openai"],
        help="LLM provider. Defaults to zhipu.",
    )
    parser.add_argument("--llm-api-base", help="Override the provider's OpenAI-compatible base URL.")
    parser.add_argument("--llm-max-tokens", type=int, help="Maximum tokens returned by each LLM call.")
    parser.add_argument("--llm-timeout", type=int, help="Per-request LLM timeout in seconds.")
    parser.add_argument("--date-column", default="date", help="Timestamp column name.")
    parser.add_argument("--value-column", default="OT", help="Target column name.")
    parser.add_argument("--debug", action="store_true", help="Enable LangGraph streaming debug mode.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use local fallback logic instead of calling an LLM.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> dict:
    config = DEFAULT_CONFIG.copy()
    # DEFAULT_CONFIG is shallow; avoid mutating the module-level model list.
    config["models"] = DEFAULT_CONFIG["models"].copy()

    if args.minimal:
        defaults = {
            "num_slices": 1,
            "input_length": 48,
            "horizon": 12,
            "k_models": 1,
            "n_candidates": 1,
            "models": ["LinearRegression"],
            "output_dir": AGENT_ROOT / "results_minimal",
            "llm_max_tokens": 1200,
            "llm_timeout": 45,
        }
    else:
        defaults = {
            "num_slices": DEFAULT_CONFIG["num_slices"],
            "input_length": DEFAULT_CONFIG["input_length"],
            "horizon": DEFAULT_CONFIG["horizon"],
            "k_models": DEFAULT_CONFIG["k_models"],
            "n_candidates": DEFAULT_CONFIG["models"]["n_candidates"],
            "models": DEFAULT_CONFIG["models"]["available_models"],
            "output_dir": AGENT_ROOT / "results",
            "llm_max_tokens": DEFAULT_CONFIG["llm_max_tokens"],
            "llm_timeout": DEFAULT_CONFIG["llm_timeout"],
        }

    selected_models = (
        [model.strip() for model in args.models.split(",") if model.strip()]
        if args.models
        else defaults["models"]
    )
    if not selected_models:
        raise ValueError("At least one model must be selected.")

    config.update(
        {
            "data_path": str((args.data_path or PROJECT_ROOT / "dataset" / "ETTh1.csv").resolve()),
            "output_dir": str((args.output_dir or defaults["output_dir"]).resolve()),
            "num_slices": args.num_slices or defaults["num_slices"],
            "input_length": args.input_length or defaults["input_length"],
            "horizon": args.horizon or defaults["horizon"],
            "k_models": args.k_models or defaults["k_models"],
            "n_candidates": args.n_candidates or defaults["n_candidates"],
            "llm_model": args.llm_model or DEFAULT_CONFIG["llm_model"],
            "llm_provider": args.llm_provider or DEFAULT_CONFIG["llm_provider"],
            "llm_api_base": args.llm_api_base or DEFAULT_CONFIG.get("llm_api_base"),
            "llm_max_tokens": args.llm_max_tokens or defaults["llm_max_tokens"],
            "llm_timeout": args.llm_timeout or defaults["llm_timeout"],
            "date_column": args.date_column,
            "value_column": args.value_column,
            "debug": args.debug,
            "verbose": args.debug,
            "offline": args.offline,
        }
    )
    config["models"]["available_models"] = selected_models
    return config


def save_reports(results: dict, output_dir: Path) -> None:
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    complete_path = reports_dir / f"complete_time_series_report_{timestamp}.json"
    with complete_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False, default=str)
    print(f"Complete results saved to: {complete_path}")

    aggregated = results.get("aggregated_results") or {}
    if not aggregated:
        return

    aggregated_path = reports_dir / f"aggregated_forecast_results_{timestamp}.json"
    summary = {
        "timestamp": timestamp,
        "aggregation_info": aggregated.get("aggregation_info", {}),
        "final_individual_predictions": aggregated.get("individual_predictions", {}),
        "final_ensemble_predictions": aggregated.get("ensemble_predictions", {}),
        "final_test_metrics": aggregated.get("test_metrics", {}),
        "final_forecast_metrics": aggregated.get("forecast_metrics", {}),
    }
    with aggregated_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False, default=str)
    print(f"Aggregated forecast results saved to: {aggregated_path}")


def print_summary(results: dict) -> None:
    aggregated = results.get("aggregated_results") or {}
    metrics = aggregated.get("test_metrics", {})
    if not aggregated:
        print("No aggregated forecast results were produced.")
        return

    print("\n" + "=" * 60)
    print("FINAL AGGREGATED FORECAST RESULTS")
    print("=" * 60)
    info = aggregated.get("aggregation_info", {})
    print(f"Number of slices processed: {info.get('num_slices', 0)}")
    print(f"Aggregation method: {info.get('aggregation_method', 'unknown')}")

    for model_name, model_metrics in metrics.items():
        label = "Ensemble" if model_name == "ensemble" else model_name
        print(
            f"{label}: MSE={model_metrics.get('mse', float('nan')):.4f}, "
            f"MAE={model_metrics.get('mae', float('nan')):.4f}, "
            f"MAPE={model_metrics.get('mape', float('nan')):.2f}%"
        )


def main() -> int:
    args = parse_args()
    config = build_config(args)

    if not args.offline:
        api_key_env = get_api_key_env_name(config["llm_provider"])
        if not os.environ.get(api_key_env):
            print(f"Error: Set {api_key_env} before running the workflow.")
            return 1

    print("=" * 60)
    print("TimeSeriesScientist")
    print("=" * 60)
    print(
        f"Configuration: {config['num_slices']} slice(s), "
        f"{config['input_length']} input steps, {config['horizon']} forecast steps"
    )
    print(f"Models: {config['models']['available_models']}")
    print(f"Output directory: {config['output_dir']}")
    mode = "offline fallback" if config["offline"] else config["llm_provider"]
    print(f"Mode: {mode}")

    start_time = time.time()
    graph = TimeSeriesAgentGraph(config=config, model=config["llm_model"], debug=config["debug"])
    results = graph.run()
    elapsed = time.time() - start_time

    print(f"\nTotal execution time: {elapsed:.2f} seconds ({elapsed / 60:.2f} minutes)")
    save_reports(results, Path(config["output_dir"]))
    print_summary(results)
    print("\nExperiment completed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
