"""Build accuracy and energy plots from the five-seed brain MRI benchmark.

Install matplotlib with: python -m pip install matplotlib
Run: python accuracy_energy.py [path/to/runs.csv] [--panel-a]

With no CSV argument, the script looks beside itself and in analysis_study_*
folders there. Output is saved beside the script at 300 dpi.
"""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


MODELS = (
    "AlexNet", "VGG16", "ResNet18", "ResNet34", "ResNet50",
    "MobileNetV2", "GoogLeNet", "DarkNet19", "EfficientNetB0", "DenseNet121",
)
SEEDS = set(range(1, 6))
METRICS = {
    "energy": ("train_cpu_gpu_kJ", 1.0),
    "accuracy": ("accuracy", 100.0),
    "time": ("training_seconds", 1 / 60),
    "cpu_power": ("train_cpu_mean_W", 1.0),
    "gpu_power": ("train_gpu_mean_W", 1.0),
    "cpu_energy": ("train_cpu_kJ", 1.0),
    "gpu_energy": ("train_gpu_kJ", 1.0),
}
PANELS = (
    ("energy", "accuracy", "CPU + GPU training energy (kJ)", "Test accuracy (%)"),
    ("time", "accuracy", "Training time (min)", "Test accuracy (%)"),
    ("cpu_power", "gpu_power", "CPU power (W)", "GPU power (W)"),
    ("cpu_energy", "gpu_energy", "CPU energy (kJ)", "GPU energy (kJ)"),
)
FRONTIER_COLOR = "#155470"
OTHER_COLOR = "#53616A"
STANDALONE_LABELS = (
    (8, 6, "bottom"), (-8, 4, "bottom"), (8, 4, "center"), (8, 0, "center"),
    (8, 5, "bottom"), (8, -12, "top"), (0, 11, "bottom"), (9, 0, "center"),
    (8, 4, "bottom"), (8, -3, "top"),
)
ACCURACY_LABELS = (
    ((8, 5), (-8, 7), (8, 3), (8, 7), (29, 11),
     (8, -14), (0, 13), (48, 16), (8, 9), (8, -14)),
    ((8, 5), (-8, 7), (8, -15), (8, 7), (29, 11),
     (8, -14), (0, 13), (48, 16), (8, 9), (8, -14)),
)
LEADER = {"arrowstyle": "-", "color": "#77848C", "linewidth": 0.6, "shrinkA": 2, "shrinkB": 4}


def locate_csv(directory, explicit_path):
    if explicit_path is not None:
        return explicit_path
    nearby = directory / "runs.csv"
    if nearby.is_file():
        return nearby
    candidates = sorted(directory.glob("analysis_study_*/runs.csv"))
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise ValueError(f"No runs.csv found in {directory} or in its analysis_study_* folders.")
    options = "\n  ".join(str(path) for path in candidates)
    raise ValueError(f"More than one runs.csv was found. Pass one of these paths explicitly:\n  {options}")


def read_runs(path):
    seeds_by_model = {model: {} for model in MODELS}
    required = {"model", "seed", *(column for column, _ in METRICS.values())}
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}.")
        for line_number, row in enumerate(reader, start=2):
            model = row["model"]
            if model not in seeds_by_model:
                raise ValueError(f"Line {line_number}: unexpected model {model!r}.")
            seed = int(row["seed"])
            if seed not in SEEDS or seed in seeds_by_model[model]:
                raise ValueError(f"Line {line_number}: unexpected or duplicate seed {seed} for {model}.")
            values = {}
            for key, (column, scale) in METRICS.items():
                value = float(row[column]) * scale
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Line {line_number}: invalid value for {column}.")
                values[key] = value
            if not 0 <= values["accuracy"] <= 100:
                raise ValueError(f"Line {line_number}: accuracy must be a fraction from 0 to 1.")
            if not math.isclose(values["energy"], values["cpu_energy"] + values["gpu_energy"], rel_tol=1e-9):
                raise ValueError(f"Line {line_number}: combined energy does not equal CPU plus GPU energy.")
            seeds_by_model[model][seed] = values
    for model, runs in seeds_by_model.items():
        if set(runs) != SEEDS:
            missing = ", ".join(str(seed) for seed in sorted(SEEDS.difference(runs)))
            raise ValueError(f"{model} is missing seed(s): {missing}.")

    stats = {}
    for model, runs in seeds_by_model.items():
        stats[model] = {}
        for metric in METRICS:
            readings = [runs[seed][metric] for seed in sorted(runs)]
            stats[model][metric] = (mean(readings), stdev(readings))
    return stats


def pareto_frontier(stats):
    points = [
        (model, values["energy"][0], values["accuracy"][0])
        for model, values in stats.items()
    ]
    return [
        model for model, energy, accuracy in sorted(points, key=lambda point: point[1])
        if not any(
            other_energy <= energy and other_accuracy >= accuracy
            and (other_energy < energy or other_accuracy > accuracy)
            for _, other_energy, other_accuracy in points
        )
    ]


def draw_panel(ax, stats, panel, frontier, *, standalone=False):
    x_metric, y_metric, x_label, y_label = PANELS[panel]
    ax.set(xlabel=x_label, ylabel=y_label)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.6, color="#E0E5E9")
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#62707A")
        ax.spines[spine].set_linewidth(0.8)
    ax.tick_params(color="#62707A", labelcolor="#202A31", length=3, pad=4)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(x=0.09, y=0.16)

    if panel == 2:
        # Reserve space on the right for the names of the closely spaced points.
        ax.set(xlim=(25.3, 40.0), ylim=(48.08, 49.18), xticks=(26, 28, 30, 32, 34))
        ax.spines["bottom"].set_bounds(25.3, 34.2)
        ax.xaxis.set_label_coords(0.303, -0.113)
        ax.yaxis.grid(False)
        ax.set_yticks((48.25, 48.50, 48.75, 49.00))
        ax.hlines(ax.get_yticks(), 25.3, 34.2, colors="#E0E5E9", linewidth=0.6, zorder=0)
    if panel == 3:
        ax.set(xlim=(41, 418), ylim=(22, 802))
    if panel in (2, 3):
        # Order the label positions by height so leaders follow the data order.
        ordered_models = sorted((m for m in MODELS if m != "VGG16"), key=lambda m: stats[m][y_metric][0])
        label_start, label_step = (48.20, 0.107) if panel == 2 else (65, 49)
        label_heights = {model: label_start + index * label_step for index, model in enumerate(ordered_models)}

    if panel == 0:
        ax.plot(
            [stats[model][x_metric][0] for model in frontier],
            [stats[model][y_metric][0] for model in frontier],
            color=FRONTIER_COLOR, linewidth=1.2, zorder=2,
        )
    for index, model in enumerate(MODELS):
        x, x_sd = stats[model][x_metric]
        y, y_sd = stats[model][y_metric]
        is_frontier = panel == 0 and model in frontier
        color = FRONTIER_COLOR if is_frontier else OTHER_COLOR
        ax.errorbar(
            x, y, xerr=x_sd, yerr=y_sd, fmt="D" if is_frontier else "o",
            color=color, markersize=4.5, capsize=1.8,
            markerfacecolor=color if is_frontier else "white",
            markeredgewidth=1.0, elinewidth=0.85, zorder=3,
        )
        if panel in (2, 3) and model != "VGG16":
            label_x = 34.65 if panel == 2 else 257
            ax.annotate(model, (x, y), xytext=(label_x, label_heights[model]),
                        ha="left", va="center", arrowprops=LEADER, color="#18242B", zorder=4)
            continue
        if panel == 3:
            ax.annotate(model, (x, y), xytext=(-8, 5), textcoords="offset points",
                        ha="right", va="bottom", color="#18242B", zorder=4)
            continue
        if standalone:
            dx, dy, vertical = STANDALONE_LABELS[index]
        elif panel == 2:
            dx, dy, vertical = 7, 10, "bottom"
        else:
            dx, dy = ACCURACY_LABELS[panel][index]
            vertical = "center"
        leader = LEADER if not standalone and math.hypot(dx, dy) > 12 else None
        ax.annotate(
            model, (x, y), xytext=(dx, dy), textcoords="offset points",
            ha="left" if dx > 0 else ("right" if dx < 0 else "center"),
            va=vertical, color="#18242B", fontsize=9.2, arrowprops=leader, zorder=4,
        )


def save_figure(stats, output, *, panel_a):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.2})
    frontier = pareto_frontier(stats)
    legend = [
        Line2D([], [], marker="D", color=FRONTIER_COLOR, lw=1.2,
               markersize=4.5, label="Pareto frontier"),
        Line2D([], [], marker="o", color=OTHER_COLOR, linestyle="none",
               markerfacecolor="white", markersize=4.5, label="Dominated models"),
    ]
    if panel_a:
        fig, ax = plt.subplots(figsize=(7.0, 4.05), layout="constrained")
        draw_panel(ax, stats, 0, frontier, standalone=True)
        ax.set(xlim=(120, 1200), ylim=(85.8, 99.4),
               xticks=[200, 400, 600, 800, 1000, 1200], yticks=[86, 88, 90, 92, 94, 96, 98])
        ax.legend(handles=legend, loc="lower right", frameon=False, fontsize=9.0)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 7.0))
        fig.subplots_adjust(left=0.094, right=0.977, top=0.951, bottom=0.12, wspace=0.34, hspace=0.37)
        for index, ax in enumerate(axes.flat):
            draw_panel(ax, stats, index, frontier)
            ax.set_title(f"({chr(97 + index)})", loc="left", fontweight="bold", pad=7)
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.015),
                   ncol=2, frameon=False, fontsize=9.0, title="Panel (a)", title_fontsize=9.0)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)
    return frontier


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="?", type=Path, help="Path to the experiment analysis runs.csv")
    parser.add_argument("--panel-a", action="store_true", help="Export the standalone Pareto panel")
    args = parser.parse_args()

    try:
        source = locate_csv(script_dir, args.runs)
        stats = read_runs(source)
        filename = "pareto_frontier.png" if args.panel_a else "accuracy_energy.png"
        output = script_dir / filename
        frontier = save_figure(stats, output, panel_a=args.panel_a)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Input: {source.resolve()}")
    print(f"Pareto frontier: {', '.join(frontier)}")
    print(f"Figure saved to: {output}")


if __name__ == "__main__":
    main()
