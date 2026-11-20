"""Brain MRI CNN benchmark: results."""

from __future__ import annotations

from .common import *
from .engine import *
from .power import *

def descriptive(rows, models):
    from scipy import stats

    results = []
    excluded = {"seed", "parameter_count", "trainable_parameter_count"}
    for name in models:
        selected = [r for r in rows if r["model"] == name]
        metrics = sorted({k for r in selected for k, v in r.items()
                          if isinstance(v, (int, float)) and k not in excluded
                          and not k.endswith(("_covered_epochs", "_monotonic"))})
        for metric in metrics:
            values = [r[metric] for r in selected if metric in r and r[metric] is not None
                      and (not metric.startswith("codecarbon_") or r.get("codecarbon_status") == "recorded")]
            n = len(values)
            if not n:
                continue
            mean = float(np.mean(values))
            sd = float(np.std(values, ddof=1)) if n > 1 else None
            margin = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n) if n > 1 else None
            results.append({"model": name, "metric": metric, "n": n, "mean": mean, "sd": sd,
                            "ci95_low": mean - margin if margin is not None else None,
                            "ci95_high": mean + margin if margin is not None else None})
    return results


def manuscript_table(folder, stats, rows, model_names):
    metrics = (
        "training_seconds", "train_cpu_mean_W", "train_gpu_mean_W", "train_cpu_kJ", "train_gpu_kJ",
        "train_cpu_gpu_kJ", "train_wall_kJ", "train_peak_allocated_MiB",
        "codecarbon_energy_kWh", "codecarbon_kgCO2e", "codecarbon_gCO2e",
        "accuracy", "macro_precision", "macro_recall", "macro_f1_score", "macro_auc",
    )
    index = {(item["model"], item["metric"]): item for item in stats}
    output = []
    for name in model_names:
        selected = [row for row in rows if row["model"] == name]
        if not selected:
            continue
        line = {"model": name, "completed_runs": len(selected),
                "parameters": selected[0]["parameter_count"]}
        for metric in metrics:
            item = index.get((name, metric))
            format_spec = ".8g" if metric.startswith("codecarbon_") else ".4f"
            line[f"{metric}_n"] = item["n"] if item else 0
            line[f"{metric}_mean"] = format(item["mean"], format_spec) if item else ""
            line[f"{metric}_sd"] = (format(item["sd"], format_spec)
                                    if item and item["sd"] is not None else "")
        output.append(line)
    csv_write(folder / "manuscript_table.csv", output)


def holm(rows, raw, adjusted):
    indices = sorted((i for i, row in enumerate(rows) if row[raw] is not None),
                     key=lambda i: rows[i][raw])
    previous = 0.0
    for rank, index in enumerate(indices):
        previous = min(1.0, max(previous, (len(indices) - rank) * rows[index][raw]))
        rows[index][adjusted] = previous


def energy_tests(rows, cfg):
    from scipy import stats

    metrics = ("train_cpu_gpu_kJ", "train_wall_kJ")
    by_model = {name: {r["seed"]: r for r in rows if r["model"] == name} for name in cfg["models"]}
    results = []
    for metric in metrics:
        if len(cfg["seeds"]) < 5 or not all(
            metric in by_model[name].get(seed, {}) for name, seed in planned_runs(cfg)
        ):
            continue
        family = []
        for a, b in itertools.combinations(cfg["models"], 2):
            seeds = cfg["seeds"]
            n = len(seeds)
            diff = np.array([by_model[a][s][metric] - by_model[b][s][metric] for s in seeds])
            mean = float(diff.mean())
            sd = float(diff.std(ddof=1))
            margin = float(stats.t.ppf(0.975, n - 1)) * sd / math.sqrt(n)
            rounded = np.round(diff, 9)
            rank_p = 1.0 if np.all(rounded == 0) else float(
                stats.wilcoxon(rounded, alternative="two-sided", method="auto").pvalue
            )
            t_p = float(stats.ttest_1samp(diff, 0).pvalue) if sd > 0 else None
            family.append({
                "metric": metric, "model_a": a, "model_b": b, "n_paired": n,
                "seeds": " ".join(map(str, seeds)), "mean_difference_kJ": mean,
                "ci95_low_kJ": mean - margin, "ci95_high_kJ": mean + margin,
                "paired_t_p": t_p, "wilcoxon_p": rank_p,
                "paired_t_holm_p": None, "wilcoxon_holm_p": None,
            })
        holm(family, "paired_t_p", "paired_t_holm_p")
        holm(family, "wilcoxon_p", "wilcoxon_holm_p")
        results.extend(family)
    return results


def pareto(rows, cfg, folder):
    n = len(cfg["seeds"])
    if n < 5 or len(cfg["models"]) < 2:
        return False
    grouped = [[r for r in rows if r["model"] == name] for name in cfg["models"]]
    if not all(len(g) == n and all("accuracy" in r and "train_cpu_gpu_kJ" in r for r in g)
               for g in grouped):
        return False
    points = []
    for name, group in zip(cfg["models"], grouped):
        energy = [r["train_cpu_gpu_kJ"] for r in group]
        accuracy = [r["accuracy"] for r in group]
        mean_kJ, mean_acc = float(np.mean(energy)), float(np.mean(accuracy))
        points.append({"model": name, "n": n, "mean_train_cpu_gpu_kJ": mean_kJ,
                       "sd_train_cpu_gpu_kJ": float(np.std(energy, ddof=1)),
                       "mean_accuracy": mean_acc, "sd_accuracy": float(np.std(accuracy, ddof=1)),
                       "accuracy_fraction_per_kJ": mean_acc / mean_kJ if mean_kJ > 0 else None})
    for p in points:
        e, a = p["mean_train_cpu_gpu_kJ"], p["mean_accuracy"]
        p["pareto"] = not any(
            q["mean_train_cpu_gpu_kJ"] <= e and q["mean_accuracy"] >= a
            and (q["mean_train_cpu_gpu_kJ"] < e or q["mean_accuracy"] > a) for q in points
        )
    points.sort(key=lambda p: p["mean_train_cpu_gpu_kJ"])
    csv_write(folder / "pareto.csv", points)
    plt = plt_module()
    fig, ax = plt.subplots(figsize=(7.2, 5), layout="constrained")
    for i, p in enumerate(points):
        e, a = p["mean_train_cpu_gpu_kJ"], p["mean_accuracy"] * 100
        ax.errorbar(e, a, xerr=p["sd_train_cpu_gpu_kJ"], yerr=p["sd_accuracy"] * 100,
                    fmt="o", color="#0a5c80" if p["pareto"] else "gray", alpha=0.8)
        ax.annotate(p["model"], (e, a), xytext=(5, 4 if i % 2 == 0 else -10),
                    textcoords="offset points", fontsize=8)
    frontier = [p for p in points if p["pareto"]]
    ax.plot([p["mean_train_cpu_gpu_kJ"] for p in frontier],
            [p["mean_accuracy"] * 100 for p in frontier], color="#0a5c80", linewidth=1)
    ax.set(xlabel="Training CPU + GPU energy (kJ)", ylabel="Final test accuracy (%)")
    ax.margins(x=0.20, y=0.15)
    fig.savefig(folder / "pareto.png", dpi=300)
    plt.close(fig)
    return True


def power_plots(folder, phases, traces):
    selected = {}
    for phase in phases:
        if phase["phase"] == "train" and phase["sensor_status"] == "ok":
            selected.setdefault(phase["model"], phase["seed"])
    traces = {str(t.path): t for t in traces}
    if not selected:
        return
    plt = plt_module()
    for name, seed in selected.items():
        intervals = [p for p in phases if p["model"] == name and p["seed"] == seed
                     and p["phase"] == "train" and p["sensor_status"] == "ok"]
        start = epoch_seconds(intervals[0]["start_utc"])
        end = epoch_seconds(intervals[-1]["end_utc"])
        if len({p["sensor_log"] for p in intervals}) != 1:
            continue
        trace = traces[intervals[0]["sensor_log"]]
        indices = np.flatnonzero((trace.timestamps >= start) & (trace.timestamps <= end))
        if not len(indices):
            continue
        width = max(1, math.ceil(len(indices) / 5000))
        bins = [indices[i:i + width] for i in range(0, len(indices), width)]
        elapsed = [float(np.mean(trace.timestamps[chunk]) - start) / 60 for chunk in bins]
        values = np.array([np.mean(trace.watts[chunk], axis=0) for chunk in bins])
        fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
        for i, title in enumerate(("CPU", "GPU")):
            ax.plot(elapsed, values[:, i], label=title, linewidth=0.8)
        ax.set(xlabel="Minutes from first training epoch", ylabel="Power (W)",
               title=f"{name}, seed {seed} ({width} samples per plotted bin)")
        ax.legend()
        fig.savefig(folder / f"power_{name}.png", dpi=300)
        plt.close(fig)


def analyze(args):
    config_path = args.out / ("protocol.json" if args.profile == "study" else "smoke_protocol.json")
    cfg = json_read(config_path)
    power = [read_trace(path, args) for path in dict.fromkeys(p.resolve() for p in args.hwinfo)]
    wall = [read_trace(path, args, wall=True) for path in dict.fromkeys(p.resolve() for p in args.wall)]
    rows, phases, pending, comparisons = [], [], [], []
    for name, seed in planned_runs(cfg):
        if (run_folder(args.out, cfg, name, seed) / "completed.json").is_file():
            row, comparison = collect_run(args, cfg, name, seed, power, wall, phases)
            rows.append(row)
            comparisons.append(comparison)
        else:
            pending.append({"model": name, "seed": seed})
    if not rows:
        raise ValueError("No completed runs to analyze.")
    folder = args.out / f"analysis_{args.profile}_{time.time_ns()}"
    folder.mkdir()
    csv_write(folder / "runs.csv", rows)
    csv_write(folder / "phase_energy.csv", phases)
    idle_fields = ("session", "idle_seed", "idle_start_utc", "idle_end_utc",
                   "idle_sensor_status", "idle_cpu_W", "idle_gpu_W", "idle_wall_status", "idle_wall_W")
    idle_baselines = {
        (row["session"], row["idle_seed"]): {key: row.get(key) for key in idle_fields}
        for row in rows if "idle_start_utc" in row
    }
    csv_write(folder / "idle_baselines.csv", idle_baselines.values(), idle_fields)
    csv_write(folder / "gpu_energy_comparison_runs.csv", comparisons)
    csv_write(folder / "gpu_energy_comparison_by_model.csv", gpu_comparison_summary(comparisons, cfg))
    stats = descriptive(rows, cfg["models"])
    csv_write(folder / "mean_sd_ci.csv", stats)
    if args.profile == "study":
        manuscript_table(folder, stats, rows, cfg["models"])
    tests = energy_tests(rows, cfg) if args.profile == "study" else []
    test_fields = ("metric", "model_a", "model_b", "n_paired", "seeds", "mean_difference_kJ",
                   "ci95_low_kJ", "ci95_high_kJ", "paired_t_p", "wilcoxon_p",
                   "paired_t_holm_p", "wilcoxon_holm_p")
    csv_write(folder / "paired_energy_tests.csv", tests, test_fields)
    has_pareto = pareto(rows, cfg, folder) if args.profile == "study" else False
    power_plots(folder, phases, power)
    notes = {
        "protocol": cfg, "dataset": json_read(args.out / "dataset.json"), "pending_runs": pending,
        "runs_with_final_test": sum("accuracy" in r for r in rows),
        "runs_with_complete_training_sensor_energy": sum("train_cpu_gpu_kJ" in r for r in rows),
        "runs_with_complete_training_wall_energy": sum("train_wall_kJ" in r for r in rows),
        "runs_with_codecarbon": sum(r.get("codecarbon_status") == "recorded" for r in rows),
        "runs_with_partial_codecarbon": sum(r.get("codecarbon_status") == "gpu_unavailable" for r in rows),
        "runs_with_paired_gpu_energy": sum(r["status"] == "ok" for r in comparisons),
        "idle_baselines": len(idle_baselines),
        "idle_baselines_with_sensor_energy": sum(
            r["idle_sensor_status"] == "ok" for r in idle_baselines.values()
        ),
        "has_pareto_plot": has_pareto, "paired_comparisons": len(tests),
        "hwinfo_inputs": [{"path": str(t.path), "columns": t.columns} for t in power],
        "wall_inputs": [{"path": str(t.path), "columns": t.columns} for t in wall],
        "sensor_tz": args.sensor_tz, "date_order": args.date_order, "max_sensor_gap_s": args.max_gap,
        "max_wall_gap_s": args.wall_max_gap,
        "energy_method": "Trapezoidal integration of timestamped power with linear interpolation at "
                         "phase boundaries; elapsed training/validation measured separately. Gross "
                         "CPU+GPU is the primary component measure. Wall power includes system components "
                         "and power-supply losses. Idle-adjusted values are secondary, signed estimates.",
        "idle_method": "Each run uses the idle baseline recorded before its seed in that session, "
                       "or the legacy session-wide baseline. The wait is fixed in time and does not "
                       "enforce a temperature threshold. Idle windows are outside train/validation energy.",
        "codecarbon_method": "Offline country-average CO2e and modeled/monitored component energy "
                             "for the combined training and validation epoch loop. "
                             "Partial GPU telemetry is excluded from CodeCarbon summary statistics.",
        "gpu_energy_comparison_method": {
            "scope": "Gross GPU energy, over the continuous training and validation epoch loop, "
                     "including gaps between phases. CodeCarbon CPU, RAM and CO2e are outside this comparison.",
            "window": "For new runs, align the CodeCarbon duration with monotonic brackets recorded "
                      "around tracker start and stop, then interpolate each endpoint to UTC using the "
                      "same local brackets. For legacy runs, use first training start to last validation "
                      "end as a proxy. The UTC-window duration difference must not exceed 1% of the "
                      "CodeCarbon duration or one second, whichever is smaller.",
            "quality_control": "Only valid pairs with positive energies and uninterrupted HWiNFO "
                               "coverage within the specified gap threshold contribute to summaries.",
            "difference": "CodeCarbon minus HWiNFO in Wh, with relative difference divided by HWiNFO "
                          "and expressed as a percentage. Model SD is sample SD across paired seeds.",
            "interpretation": "Software telemetry cross-check on the same GPU. Both readings may rely "
                              "on shared hardware sensors. Differences do not establish absolute accuracy, "
                              "calibration or equivalence. Smoke results are exploratory.",
        },
        "inference": "Training seeds are the paired experimental units. Confidence intervals describe "
                     "variation across seeds on the fixed split, not patient-level uncertainty. "
                     "Paired t assumes approximately normal differences; Wilcoxon assumes symmetric "
                     "differences. Holm is applied within each metric and test family. With five "
                     "nonzero pairs the smallest exact two-sided Wilcoxon p-value is 0.0625. "
                     "Absent tests or Pareto files indicate insufficient paired runs or sensor coverage.",
    }
    json_write(folder / "analysis.json", notes)
    print(f"Report: {folder}")
    print(f"Completed runs: {len(rows)} | final tests: {notes['runs_with_final_test']} | "
          f"training energy covered: {notes['runs_with_complete_training_sensor_energy']}/{len(rows)} | "
          f"CodeCarbon estimates: {notes['runs_with_codecarbon']}/{len(rows)} | "
          f"paired GPU energy: {notes['runs_with_paired_gpu_energy']}/{len(rows)}")
    if idle_baselines:
        print(f"Idle baselines with HWiNFO coverage: "
              f"{notes['idle_baselines_with_sensor_energy']}/{len(idle_baselines)}")
    if power and notes["runs_with_complete_training_sensor_energy"] < len(rows):
        print("Inspect sensor_status in phase_energy.csv. Missing intervals are not estimated.")
    if power and notes["runs_with_paired_gpu_energy"] < len(rows):
        print("Inspect status in gpu_energy_comparison_runs.csv for unpaired measurements.")
