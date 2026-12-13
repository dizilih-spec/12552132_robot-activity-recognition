"""Aggregate ``runs/<experiment>/split_<seed>/result.json`` into a table and report figures.

Usage:  python scripts/make_report.py --runs runs --figures docs/figures
Writes: docs/figures/results_table.md (mean ± std over splits), learning_curves.png,
        confusion_matrix_<experiment>.png (summed over all test splits).
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")  # no display in CI / Colab background runs
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from robot_activity_recognition.constants import ACTION_NAMES  # noqa: E402


def load_results(runs_directory: str) -> dict[str, list[dict]]:
    """Map experiment name -> list of per-split results (sorted by split)."""
    results: dict[str, list[dict]] = {}
    for path in sorted(glob.glob(os.path.join(runs_directory, "*", "split_*", "result.json"))):
        experiment = os.path.basename(os.path.dirname(os.path.dirname(path)))
        with open(path) as file:
            results.setdefault(experiment, []).append(json.load(file))
    return results


def _mean_and_std(per_split: list[dict], split_key: str, metric: str) -> tuple[float, float]:
    values = np.array([result[split_key][metric] for result in per_split])
    return float(values.mean()), float(values.std())


def results_table(results: dict[str, list[dict]]) -> str:
    reference = results.get("00_random_forest")
    lines = [
        "| Experiment | Test macro-F1 | Test accuracy | Val macro-F1 | Splits won vs. RF "
        "| Parameters |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, per_split in results.items():
        test_f1, test_f1_std = _mean_and_std(per_split, "test_metrics", "macro_f1")
        test_accuracy, test_accuracy_std = _mean_and_std(per_split, "test_metrics", "accuracy")
        validation_f1, _ = _mean_and_std(per_split, "validation_metrics", "macro_f1")
        wins = "–"
        if reference is not None and name != "00_random_forest":
            won = sum(
                own["test_metrics"]["macro_f1"] > rf["test_metrics"]["macro_f1"]
                for own, rf in zip(per_split, reference, strict=True)
            )
            wins = f"{won}/{len(per_split)}"
        parameters = per_split[0].get("number_of_parameters", "–")
        lines.append(
            f"| {name} | **{test_f1:.1f}** ± {test_f1_std:.1f} "
            f"| {test_accuracy:.1f} ± {test_accuracy_std:.1f} | {validation_f1:.1f} "
            f"| {wins} | {parameters} |"
        )
    return "\n".join(lines)


def plot_learning_curves(results: dict[str, list[dict]], names: list[str], path: str) -> None:
    """Curves of the first split, for the experiments named in ``names``."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name in names:
        history = results[name][0]["history"]
        epochs = [row["epoch"] for row in history]
        axes[0].plot(epochs, [row["train_loss"] for row in history], label=name)
        (line,) = axes[1].plot(epochs, [row["validation_macro_f1"] for row in history], label=name)
        axes[1].plot(
            epochs,
            [row["train_macro_f1"] for row in history],
            linestyle=":",
            color=line.get_color(),
        )
    axes[0].set(title="Training loss (split 0)", xlabel="epoch")
    axes[1].set(title="Macro-F1, split 0 (solid: validation, dotted: train)", xlabel="epoch")
    axes[1].set_ylabel("%")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def plot_confusion_matrix(per_split: list[dict], title: str, path: str) -> None:
    matrix = np.sum([result["test_metrics"]["confusion_matrix"] for result in per_split], axis=0)
    matrix = matrix.astype(float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)
    figure, axis = plt.subplots(figsize=(8, 7))
    axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(ACTION_NAMES)), ACTION_NAMES, rotation=90, fontsize=8)
    axis.set_yticks(range(len(ACTION_NAMES)), ACTION_NAMES, fontsize=8)
    for row in range(len(ACTION_NAMES)):
        for column in range(len(ACTION_NAMES)):
            if matrix[row, column] > 0:
                axis.text(
                    column,
                    row,
                    int(matrix[row, column]),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if normalized[row, column] > 0.5 else "black",
                )
    axis.set(title=title, xlabel="predicted", ylabel="true")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--figures", default="docs/figures")
    parser.add_argument("--curves", nargs="*", help="experiments shown in learning_curves.png")
    parser.add_argument("--confusion", nargs="*", default=[], help="experiments to plot")
    arguments = parser.parse_args()
    os.makedirs(arguments.figures, exist_ok=True)

    results = load_results(arguments.runs)
    table = results_table(results)
    with open(os.path.join(arguments.figures, "results_table.md"), "w") as file:
        file.write(table + "\n")
    print(table)

    curve_names = arguments.curves or [n for n, r in results.items() if r[0].get("history")]
    plot_learning_curves(
        results, curve_names, os.path.join(arguments.figures, "learning_curves.png")
    )
    for name in arguments.confusion:
        plot_confusion_matrix(
            results[name],
            f"{name}: all test splits",
            os.path.join(arguments.figures, f"confusion_matrix_{name}.png"),
        )


if __name__ == "__main__":
    main()
