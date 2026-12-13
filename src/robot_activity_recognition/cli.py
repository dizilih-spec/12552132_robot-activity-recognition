"""Command line entry point: ``robot-activity-recognition <command> ...``.

Commands
    build-cache   raw dataset (folder or train.zip) -> proprioception cache (.npz)
    baseline      Random Forest on statistical features (the "classic" to beat)
    train         train one deep model from a YAML config
    sweep         train every config in a folder and write a comparison table
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

from robot_activity_recognition.data.cache_builder import build_cache


def _load_splits(cache_path: str, split_seed: int):
    from robot_activity_recognition.data.segments import load_segment_collection, split_by_recording

    collection, original_splits = load_segment_collection(cache_path)
    return split_by_recording(collection, original_splits, seed=split_seed)


def _write_json(path: str, content) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as file:
        json.dump(content, file, indent=2)


def run_baseline(arguments: argparse.Namespace) -> None:
    from robot_activity_recognition.classical_baseline import run_random_forest_baseline

    for split_seed in arguments.split_seeds:
        splits = _load_splits(arguments.cache, split_seed)
        result = run_random_forest_baseline(splits, seed=split_seed)
        directory = os.path.join(arguments.output, "00_random_forest", f"split_{split_seed}")
        _write_json(os.path.join(directory, "result.json"), result)
        print(
            f"Random Forest split {split_seed}  "
            f"val macro-F1 {result['validation_metrics']['macro_f1']:.2f}  "
            f"test macro-F1 {result['test_metrics']['macro_f1']:.2f}  "
            f"test accuracy {result['test_metrics']['accuracy']:.2f}"
        )


def run_training(
    config_paths: list[str], cache_path: str, output: str, split_seeds: list[int] | None = None
) -> list[dict]:
    """Train every config; with ``split_seeds`` each config is repeated on several random
    session splits (seed = split seed) and saved as ``<output>/<name>/split_<seed>``."""
    from robot_activity_recognition.config import load_config
    from robot_activity_recognition.training import train_experiment

    rows = []
    for config_path in config_paths:
        config = load_config(config_path)
        for split_seed in split_seeds if split_seeds is not None else [config.split_seed]:
            if split_seeds is not None:
                config.split_seed = config.seed = split_seed
            run_directory = os.path.join(output, config.name)
            if split_seeds is not None:
                run_directory = os.path.join(run_directory, f"split_{split_seed}")
            splits = _load_splits(cache_path, config.split_seed)
            result = train_experiment(config, splits, run_directory, verbose=False)
            rows.append({**result.summary_row(), "split_seed": split_seed})
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robot-activity-recognition")
    commands = parser.add_subparsers(dest="command", required=True)

    cache_parser = commands.add_parser("build-cache")
    cache_parser.add_argument("--source", required=True)
    cache_parser.add_argument("--output", required=True)

    for command in ("baseline", "train", "sweep"):
        command_parser = commands.add_parser(command)
        command_parser.add_argument("--cache", required=True)
        command_parser.add_argument("--output", default="runs")
        if command in ("baseline", "sweep"):
            # Several random session splits: with ~90 sessions a single test split holds only
            # ~100 segments, so one split alone gives a noisy estimate.
            command_parser.add_argument("--split-seeds", type=int, nargs="+", default=[0])
        if command == "train":
            command_parser.add_argument("--config", required=True)
        if command == "sweep":
            command_parser.add_argument("--config-directory", default="configs")
            command_parser.add_argument("--configs", nargs="*", help="subset of config files")

    arguments = parser.parse_args(argv)
    if arguments.command == "build-cache":
        build_cache(arguments.source, arguments.output)
    elif arguments.command == "baseline":
        run_baseline(arguments)
    elif arguments.command == "train":
        run_training([arguments.config], arguments.cache, arguments.output)
    else:
        config_paths = arguments.configs or sorted(
            glob.glob(os.path.join(arguments.config_directory, "*.yaml"))
        )
        rows = run_training(config_paths, arguments.cache, arguments.output, arguments.split_seeds)
        _write_json(os.path.join(arguments.output, "sweep_summary.json"), rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
