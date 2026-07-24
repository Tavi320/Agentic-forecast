#!/usr/bin/env python3
"""Run Planner -> Executor -> Reporter on an existing prepared dataset."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from config.default_config import DEFAULT_CONFIG, LLM_CONFIG
from graph.agent_graph import TimeSeriesAgentGraph
from utils.strategy_memory import compact_candidate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", help="Prepared dataset directory")
    parser.add_argument(
        "--output",
        help="Result root directory; each invocation creates a run_TIMESTAMP subdirectory",
    )
    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda", "mps"), default="auto"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        help="Hard maximum epochs for each candidate model; overrides LLM requests above it",
    )
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-attempts", type=int)
    parser.add_argument("--min-baseline-improvement", type=float)
    parser.add_argument("--memory-path")
    parser.add_argument("--no-memory", action="store_true")
    parser.add_argument("--no-llm", action="store_true")
    parser.add_argument("--llm-provider", choices=("zhipu", "openai"))
    parser.add_argument("--llm-model")
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def _create_run_directory(result_root: str | Path) -> Path:
    """Create a unique per-run directory below one stable result root."""
    root = Path(result_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    stem = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    destination = root / stem
    suffix = 2
    while destination.exists():
        destination = root / f"{stem}_{suffix:02d}"
        suffix += 1
    destination.mkdir()
    return destination


def _build_config(
    args: argparse.Namespace,
    run_directory: Path,
    result_root: Path,
) -> Dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    if args.prepared:
        config["prepared_data_dir"] = args.prepared
    config["output_dir"] = str(run_directory)
    if not args.memory_path:
        # Keep one memory ledger at the result root so isolated runs still share history.
        config["memory"]["path"] = str(result_root / "strategy_memory.json")
    config["executor"]["device"] = args.device

    training = config["executor"]["training"]
    for argument, key in (
        (args.epochs, "epochs"),
        (args.batch_size, "batch_size"),
        (args.learning_rate, "learning_rate"),
        (args.num_workers, "num_workers"),
    ):
        if argument is not None:
            training[key] = argument
    if args.epochs is not None:
        if args.epochs < 1:
            raise ValueError("--epochs must be at least 1")
        config["executor"]["max_epochs"] = args.epochs

    if args.no_llm:
        config["planner"]["use_llm"] = False
        config["critic"]["use_llm"] = False
        config["report"]["use_llm"] = False
    if args.max_attempts is not None:
        config["critic"]["max_attempts"] = max(1, args.max_attempts)
    if args.min_baseline_improvement is not None:
        config["critic"]["min_baseline_improvement"] = args.min_baseline_improvement
    if args.no_memory:
        config["memory"]["enabled"] = False
    if args.memory_path:
        config["memory"]["path"] = args.memory_path
    if args.llm_provider:
        config["llm_provider"] = args.llm_provider
        if not args.llm_model:
            config["llm_model"] = LLM_CONFIG[args.llm_provider]["model"]
    if args.llm_model:
        config["llm_model"] = args.llm_model
    return config


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.debug else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    result_root = Path(args.output or DEFAULT_CONFIG["output_dir"])
    run_directory = _create_run_directory(result_root)
    config = _build_config(args, run_directory, result_root.expanduser().resolve())
    logging.info("Writing this workflow run to %s", run_directory)
    result = TimeSeriesAgentGraph(
        config,
        model=config["llm_model"],
        debug=args.debug,
    ).run(
        prepared_directory=args.prepared,
        output_dir=str(run_directory),
    )

    output_dir = Path(result["output_dir"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "report.md"
    report_path.write_text(str(result["report"]), encoding="utf-8")
    execution = result["execution_result"]
    summary = {
        "status": execution.get("status"),
        "workflow_status": result.get("workflow_status"),
        "stop_reason": result.get("stop_reason"),
        "prepared_directory": result["prepared_directory"],
        "analyzer_summary": result["analyzer_report"]["summary"],
        "plan": result["plan"],
        "attempts": [
            compact_candidate(candidate)
            for candidate in result.get("candidate_results", [])
        ],
        "final_critique": result.get("final_candidate", {}).get("critique", {}),
        "execution_result": {
            key: value
            for key, value in execution.items()
            if key not in {"prediction", "ground_truth", "training_history"}
        },
        "memory_path": result.get("memory_path"),
        "report_path": str(report_path),
    }
    summary_path = output_dir / "workflow_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Workflow summary: {summary_path}")


if __name__ == "__main__":
    main()
