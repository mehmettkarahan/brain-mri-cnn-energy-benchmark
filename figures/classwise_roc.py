"""Generate class-wise ROC curves from the brain MRI benchmark test predictions.

Usage:
    python classwise_roc.py [PROJECT_DIRECTORY] [--output FIGURE.png]

PROJECT_DIRECTORY contains study/<model>/seed_<n>/predictions.csv.
The study directory itself can also be passed.
Dependencies: numpy, matplotlib, scikit-learn.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


MODELS = [
    "AlexNet", "VGG16", "ResNet18", "ResNet34", "ResNet50", "MobileNetV2",
    "GoogLeNet", "DarkNet19", "EfficientNetB0", "DenseNet121",
]
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
FALSE_POSITIVES = np.arange(601)

def summarize_roc(study_dir):
    summary = {}
    reference_images = None
    for model in MODELS:
        curves = {label: [] for label in CLASSES}
        for seed in range(1, 6):
            folder = study_dir / model / f"seed_{seed}"
            path = folder / "predictions.csv"
            with path.open(encoding="utf-8-sig", newline="") as source:
                records = list(csv.DictReader(source))

            images = {row["path"]: row["true"] for row in records}
            if len(records) != 800 or len(images) != 800:
                raise ValueError(f"{path}: expected 800 unique test images.")
            if reference_images is None:
                reference_images = images
            if images != reference_images:
                raise ValueError(f"{path}: test paths or labels differ from the first run.")

            metrics_path = folder / "test_metrics.json"
            recorded = json.loads(metrics_path.read_bytes()) if metrics_path.is_file() else None
            for label in CLASSES:
                true = np.asarray([row["true"] == label for row in records])
                probability = np.asarray([float(row[f"p_{label}"]) for row in records])
                if true.sum() != 200:
                    raise ValueError(f"{path}: expected 200 test images for {label}.")
                if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
                    raise ValueError(f"{path}: invalid probabilities for {label}.")

                fpr, tpr, _ = roc_curve(true, probability, drop_intermediate=False)
                false_positive_counts = np.rint(fpr * 600).astype(int)
                # Take the highest achievable TPR at each common false-positive count.
                indices = np.searchsorted(false_positive_counts, FALSE_POSITIVES, side="right") - 1
                curves[label].append(tpr[indices])
                if recorded is not None:
                    auc = roc_auc_score(true, probability)
                    if abs(auc - recorded[f"auc_{label}"]) > 1e-12:
                        raise ValueError(f"{path}: calculated AUC differs from the stored AUC for {label}.")

        summary[model] = {label: np.mean(seed_rates, axis=0) for label, seed_rates in curves.items()}
    return summary


def plot_figure(summary, output):
    fpr = np.r_[0., FALSE_POSITIVES / 600]

    styles = [
        ("#24589E", "-"), ("#A0481F", "-"), ("#147D65", "-"), ("#8C529A", "--"),
        ("#5E6351", "--"), ("#D08300", "-."), ("#087B9B", "-"), ("#942E48", "--"),
        ("#6354A2", "-."), ("#353D47", ":"),
    ]
    titles = ["(a) Glioma", "(b) Meningioma", "(c) No tumor", "(d) Pituitary tumor"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelcolor": "#1E2730",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#606A73",
        "axes.linewidth": .8,
        "xtick.color": "#303943",
        "ytick.color": "#303943",
        "xtick.labelsize": 8.7,
        "ytick.labelsize": 8.7,
        "legend.fontsize": 8.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.2))
    fig.subplots_adjust(left=.102, right=.97, top=.953, bottom=.17, wspace=.31, hspace=.425)
    fmt = FuncFormatter(lambda x, p: f"{x:g}")

    for ax, label, title in zip(axes.flat, CLASSES, titles):
        ax.set_title(title, loc="left", fontsize=10.3, fontweight="semibold", color="#1E2730", pad=6.5)
        ax.set_xlabel("False positive rate", labelpad=3.5)
        ax.set_ylabel("True positive rate", labelpad=5)
        ax.set(xlim=(0, 1), ylim=(0, 1.018))
        ax.set_xticks([0, .25, .5, .75, 1])
        ax.set_yticks([0, .25, .5, .75, 1])
        ax.xaxis.set_major_formatter(fmt)
        ax.yaxis.set_major_formatter(fmt)
        ax.set_axisbelow(True)
        ax.grid(True, color="#E0E5E9", linewidth=.55)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.8, pad=2.8)
        ax.plot([0, 1], [0, 1], color="#97A4AF", linestyle=(0, (3, 4)), linewidth=.8, zorder=1)

        inset = ax.inset_axes([.38, .123, .56, .51])
        inset.set(xlim=(0, .15), ylim=(.50, 1.015))
        inset.xaxis.set_major_locator(FixedLocator([0, .05, .10, .15]))
        inset.yaxis.set_major_locator(FixedLocator([.50, .75, 1]))
        inset.xaxis.set_major_formatter(fmt)
        inset.yaxis.set_major_formatter(fmt)
        inset.tick_params(labelsize=8.1, length=2.5, pad=1.6)
        inset.set_axisbelow(True)
        inset.grid(True, color="#E0E5E9", linewidth=.50)
        inset.patch.set_facecolor("white")

        for model, (color, linestyle) in zip(MODELS, styles):
            vals = np.r_[0., summary[model][label]]
            ax.step(fpr, vals, where="post", color=color, linestyle=linestyle, linewidth=1.03, alpha=.94)
            inset.step(fpr, vals, where="post", color=color, linestyle=linestyle, linewidth=1.0, alpha=.96)

    handles = [Line2D([0], [0], color=color, linestyle=linestyle, linewidth=1.65, label=name)
               for name, (color, linestyle) in zip(MODELS, styles)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.515, .03), ncol=5,
               frameon=False, handlelength=2.45, handletextpad=.60, columnspacing=1.55, labelspacing=.7)
    fig.savefig(output, dpi=300, facecolor="white", format="png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate class-wise ROC curves from the five-seed test predictions.")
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
        help="Destination PNG (default: classwise_roc.png in the project directory).",
    )
    args = parser.parse_args()

    root = args.project_directory
    study_dir = root if root.name == "study" else root / "study"
    output = args.output or Path(__file__).resolve().parent / "classwise_roc.png"
    if output.suffix.lower() != ".png":
        parser.error("--output must have a .png extension.")

    try:
        summary = summarize_roc(study_dir)
        output.parent.mkdir(parents=True, exist_ok=True)
        plot_figure(summary, output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    print(f"class-wise ROC curves saved to {output.resolve()}")


if __name__ == "__main__":
    main()
