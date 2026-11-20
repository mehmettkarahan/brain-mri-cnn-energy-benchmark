"""Generate the 300 dpi training and validation curves from the released epoch logs.

Usage:
    python training_validation.py [PROJECT_DIRECTORY] [--output FIGURE.png]

PROJECT_DIRECTORY contains study/<model>/seed_<n>/epochs.csv.
The study directory itself can also be passed.
Dependencies: numpy, matplotlib.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np


MODELS = [
    "AlexNet", "VGG16", "ResNet18", "ResNet34", "ResNet50", "MobileNetV2",
    "GoogLeNet", "DarkNet19", "EfficientNetB0", "DenseNet121",
]
METRICS = ("train_accuracy", "validation_accuracy", "train_loss", "validation_loss")
EPOCHS = np.arange(1, 26)

def summarize_epochs(study_dir):
    statistics = {}
    for model in MODELS:
        seed_curves = []
        for seed in range(1, 6):
            source_path = study_dir / model / f"seed_{seed}" / "epochs.csv"
            with source_path.open(newline="", encoding="utf-8-sig") as source:
                rows = list(csv.DictReader(source))

            if [int(row["epoch"]) for row in rows] != EPOCHS.tolist():
                raise ValueError(f"{source_path}: expected epochs 1 through 25 in order.")

            curves = np.asarray([[float(row[key]) for key in METRICS] for row in rows])
            if not np.isfinite(curves).all():
                raise ValueError(f"{source_path}: one or more metrics are not finite.")
            seed_curves.append(curves)

        values = np.stack(seed_curves, axis=0)
        statistics[model] = (values.mean(axis=0), values.std(axis=0, ddof=1))
    return statistics


def plot_figure(statistics, output):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.labelsize": 9,
        "axes.edgecolor": "#606A73",
        "axes.labelcolor": "#1E2730",
        "axes.linewidth": 0.8,
        "xtick.color": "#303943",
        "ytick.color": "#303943",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.3,
        "savefig.facecolor": "white",
    })
    palette = ["#24589E", "#A0481F", "#147D65", "#8C529A", "#5E6351",
               "#D08300", "#087B9B", "#942E48", "#6354A2", "#353D47"]
    patterns = ["-", "-", "-", "--", "--", "-.", "-", "--", "-.", ":"]
    markers = ["o", "s", "^", "v", "D", "X", "P", "d", "<", ">"]
    styles = {name: (color, pattern, marker)
              for name, color, pattern, marker in zip(MODELS, palette, patterns, markers)}

    fig, grid = plt.subplots(2, 2, figsize=(7.6, 6.0))
    fig.subplots_adjust(left=.105, right=.978, top=.95, bottom=.170, wspace=.285, hspace=.39)
    titles = ["(a) Training accuracy", "(b) Validation accuracy",
              "(c) Training loss", "(d) Validation loss"]
    for index, (ax, title) in enumerate(zip(grid.flat, titles)):
        is_accuracy = index < 2
        scale = 100 if is_accuracy else 1
        ax.set_title(title, loc="left", fontsize=9.65, fontweight="semibold", color="#1E2730", pad=6.3)
        ax.set_xlim(1, 25)
        ax.set_xticks([1, 5, 10, 15, 20, 25])
        ax.set_xlabel("Epoch", labelpad=3)
        ax.set_ylabel("Accuracy (%)" if is_accuracy else "Cross-entropy loss")
        ax.set_axisbelow(True)
        ax.grid(True, axis="y", which="major", color="#DCE2E8", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", which="major", length=2.8, pad=2.5)
        ax.tick_params(axis="y", which="minor", length=0)
        if is_accuracy:
            ax.set_ylim(55, 101.4)
            ax.set_yticks([60, 70, 80, 90, 100])
        else:
            ax.set_yscale("log")
            lower = 0.00025 if index == 2 else .027
            ax.set_ylim(lower, 1.6)
            ticks = [.0003, .001, .003, .01, .03, .1, .3, 1] if index == 2 else [.03, .06, .1, .2, .4, .8, 1.5]
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
        for name in MODELS:
            mean, sd = statistics[name]
            avg, spread = mean[:, index] * scale, sd[:, index] * scale
            color, pattern, _ = styles[name]
            ax.fill_between(EPOCHS, avg - spread, avg + spread, color=color, alpha=.115, linewidth=0)
        for name in MODELS:
            mean, _ = statistics[name]
            color, pattern, marker = styles[name]
            ax.plot(EPOCHS, mean[:, index] * scale, color=color, linestyle=pattern,
                    linewidth=1.27, marker=marker, markersize=2.7, markevery=[0, 5, 11, 17, 24],
                    markeredgewidth=.3, markeredgecolor="white", solid_capstyle="round")

    handles = [Line2D([0], [0], color=styles[name][0], linestyle=styles[name][1],
                      marker=styles[name][2], markersize=4.0, linewidth=1.45, label=name,
                      markeredgecolor="white", markeredgewidth=.3)
               for name in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.519, .027), ncol=5,
               frameon=False, handlelength=2.55, handletextpad=.65, columnspacing=1.6, labelspacing=.7)
    fig.savefig(output, dpi=300, facecolor="white", format="png")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
        help="Destination PNG (default: training_validation.png in the project directory).",
    )
    args = parser.parse_args()

    root = args.project_directory
    study_dir = root if root.name == "study" else root / "study"
    output = args.output or Path(__file__).resolve().parent / "training_validation.png"
    if output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension.")

    try:
        statistics = summarize_epochs(study_dir)
        output.parent.mkdir(parents=True, exist_ok=True)
        plot_figure(statistics, output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    print(f"training and validation curves saved to {output.resolve()}")


if __name__ == "__main__":
    main()
