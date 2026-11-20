"""Generate confusion matrices from the five-seed brain MRI benchmark.

Usage:
    python confusion_matrices.py [PROJECT_DIRECTORY] [--output FIGURE.png]

PROJECT_DIRECTORY contains study/<model>/seed_<n>/confusion_matrix.csv.
The study directory itself can also be passed.
Dependencies: numpy, matplotlib.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


MODELS = (
    "AlexNet", "VGG16", "ResNet18", "ResNet34", "ResNet50", "MobileNetV2",
    "GoogLeNet", "DarkNet19", "EfficientNetB0", "DenseNet121",
)
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
TICK_LABELS = ("G", "M", "N", "P")


def mean_confusion_matrices(study_dir):
    averages = {}
    for model in MODELS:
        seed_percentages = []
        for seed in range(1, 6):
            path = study_dir / model / f"seed_{seed}" / "confusion_matrix.csv"
            with path.open(newline="", encoding="utf-8-sig") as source:
                rows = list(csv.DictReader(source))

            by_label = {row["true_class"]: row for row in rows}
            if len(rows) != len(CLASSES) or set(by_label) != set(CLASSES):
                raise ValueError(f"{path}: expected one row for each of the four classes.")

            counts = np.array(
                [[int(by_label[actual][predicted]) for predicted in CLASSES] for actual in CLASSES]
            )
            support = counts.sum(axis=1, keepdims=True)
            if np.any(counts < 0) or np.any(support != 200):
                raise ValueError(f"{path}: each true class must contain 200 test images.")

            seed_percentages.append(100 * counts / support)

        averages[model] = np.mean(seed_percentages, axis=0)
    return averages


def plot_figure(averages, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelcolor": "#1E2730",
        "axes.edgecolor": "#83909B",
        "axes.linewidth": .7,
        "xtick.color": "#303943",
        "ytick.color": "#303943",
    })
    fig, axes = plt.subplots(2, 5, figsize=(7.6, 4.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=.082, right=.985, top=.925, bottom=.235, wspace=.19, hspace=.37)

    for ax, model in zip(axes.flat, MODELS):
        values = averages[model]
        heatmap = ax.imshow(
            values, cmap="Blues", vmin=0, vmax=100, interpolation="nearest", aspect="equal",
        )
        ax.set_title(model, fontsize=9.15, fontweight="semibold", color="#1E2730", pad=5)
        ax.set_xticks(np.arange(4), labels=TICK_LABELS)
        ax.set_yticks(np.arange(4), labels=TICK_LABELS)
        ax.tick_params(axis="both", which="major", length=0, pad=3, labelsize=8.4)
        ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
        ax.tick_params(which="minor", length=0)
        ax.grid(which="minor", color="white", linewidth=.75)
        for (i, j), value in np.ndenumerate(values):
            ax.text(j, i, f"{value:.1f}".removesuffix(".0"), ha="center", va="center",
                    fontsize=8.3, color="white" if value >= 60 else "#1E2E3B")
    fig.supylabel("True class", x=.015, fontsize=9.7, color="#1E2730")
    fig.supxlabel("Predicted class", y=.145, fontsize=9.7, color="#1E2730")

    legend_axis = fig.add_axes([.34, .057, .32, .026])
    legend = fig.colorbar(heatmap, cax=legend_axis, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    legend.ax.xaxis.set_label_position("top")
    legend.ax.set_xlabel("Mean row percentage (%)", fontsize=8.8, labelpad=4)
    legend.ax.tick_params(labelsize=8.25, length=2, pad=2)
    legend.outline.set_linewidth(.65)

    fig.savefig(output, dpi=300, facecolor="white", format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate confusion matrices from the five-seed confusion matrices.")
    parser.add_argument(
        "project_directory",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory containing study/, or the study/ directory itself.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination PNG (default: classwise_confusion.png in the project directory).",
    )
    args = parser.parse_args()

    root = args.project_directory
    study_dir = root if root.name == "study" else root / "study"
    output = args.output or Path(__file__).resolve().parent / "classwise_confusion.png"
    if output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension.")

    try:
        averages = mean_confusion_matrices(study_dir)
        output.parent.mkdir(parents=True, exist_ok=True)
        plot_figure(averages, output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    print(f"confusion matrices saved to {output.resolve()}")


if __name__ == "__main__":
    main()
