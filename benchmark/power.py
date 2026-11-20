"""Brain MRI CNN benchmark: power."""

from __future__ import annotations

from .common import *
from .engine import *

def epoch_seconds(value):
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.utcoffset() is None:
        raise ValueError(f"Timestamp requires an explicit UTC offset: {value!r}")
    return parsed.timestamp()


def hw_timestamp(date, clock, order, zone):
    fields = re.split(r"[-./]", date.strip())
    if len(fields) != 3:
        raise ValueError(f"Unsupported date: {date!r}")
    values = dict(zip(order, map(int, fields)))
    year = values["Y"]
    if year < 100:
        year += 2000
    clock_match = re.fullmatch(r"(\d{1,2}):(\d{1,2}):(\d{1,2})(?:[.,](\d{1,6}))?"
                               r"\s*(AM|PM)?", clock.strip(), re.IGNORECASE)
    if not clock_match:
        raise ValueError(f"Unsupported time: {clock!r}")
    hours, minutes, seconds, fraction, ampm = clock_match.groups()
    hour = int(hours)
    if ampm:
        if not 1 <= hour <= 12:
            raise ValueError(f"Invalid 12-hour time: {clock!r}")
        hour = hour % 12 + 12 * (ampm.upper() == "PM")
    naive = datetime(year, values["M"], values["D"], hour, int(minutes), int(seconds),
                     int((fraction or "").ljust(6, "0")))
    aware = naive.replace(tzinfo=zone)
    if aware.utcoffset() != naive.replace(tzinfo=zone, fold=1).utcoffset():
        raise ValueError("Ambiguous local time around a clock change. Log in a fixed offset zone.")
    return aware.timestamp()


def sensor_number(value):
    number = float(value.strip().replace(",", "."))
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Invalid power value: {value!r}")
    return number


@dataclass
class Trace:
    path: Path
    timestamps: np.ndarray
    watts: np.ndarray
    columns: tuple
    diagnostic_names: tuple = ()


def column_index(headers, requested, choices):
    names = [value.strip() for value in headers]
    if requested:
        matches = [i for i, value in enumerate(names) if value.casefold() == requested.strip().casefold()]
    else:
        matches = [i for i, value in enumerate(names)
                   if key(unicodedata.normalize("NFKD", value.casefold().replace("ı", "i"))) in choices]
    if len(matches) != 1:
        raise ValueError(f"Expected one column for {requested or sorted(choices)}, found "
                         f"{[names[i] for i in matches]}. CSV headers: {names}")
    return matches[0]


def read_trace(path, args, wall=False):
    with path.open("rb") as file:
        prefix = file.read(4)
    encodings = ("utf-16",) if prefix.startswith((b"\xff\xfe", b"\xfe\xff")) else (
        "utf-8-sig", "cp1254", "cp1252"
    )
    for encoding in encodings:
        try:
            with path.open(encoding=encoding, newline="") as file:
                return read_trace_rows(file, path, args, wall)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unable to decode {path}")


def read_trace_rows(file, path, args, wall):
    first_line = file.readline()
    if not first_line.strip() or "\x00" in first_line:
        raise ValueError(f"Missing or invalid CSV header: {path}")
    delimiter = max((",", ";", "\t"), key=lambda candidate: first_line.count(candidate))
    file.seek(0)
    reader = csv.reader(file, delimiter=delimiter)
    headers = next(reader)
    if wall:
        timestamp = column_index(headers, None, {"timestamp"})
        columns = (column_index(headers, None, {"wallw"}),)
    else:
        zone = ZoneInfo(args.sensor_tz)
        date = column_index(headers, None, {"date", "tarih"})
        clock = column_index(headers, None, {"time", "saat"})
        columns = (
            column_index(headers, args.cpu_column, {"cpuallpowerconsumptionw", "allcpupowerconsumptionw",
                                                   "cpupackagepowerw", "cputumguctuketimiw"}),
            column_index(headers, args.gpu_column, {"gpupowerconsumptionw", "gpupowerw", "gputotalpowerw",
                                                   "gputotalboardpowerw", "gpuguctuketimiw"}),
        )
    diagnostic_names = ()
    if not wall:
        requested = [(name, column) for name, column in (
            ("gpu_load_pct", args.gpu_load_column), ("gpu_temp_C", args.gpu_temp_column),
            ("cpu_temp_C", args.cpu_temp_column),
        ) if column]
        diagnostic_names = tuple(name for name, _ in requested)
        columns += tuple(column_index(headers, column, set()) for _, column in requested)
    if len(set(columns)) != len(columns):
        raise ValueError(f"{path}: specify distinct sensor columns.")
    timestamps, power = array("d"), array("d")
    repeated_header = False
    for line, row in enumerate(reader, start=2):
        if not row or not any(row):
            continue
        # The final HWiNFO header can contain extra channels after the data columns.
        if row == headers or (not wall and len(row) > max(date, clock, *columns)
                              and all(row[i] == headers[i] for i in (date, clock, *columns))):
            repeated_header = True
            continue
        # HWiNFO appends its sensor group names after repeating the column headers.
        if not wall and repeated_header and len(row) > max(date, clock):
            if (not row[date].strip() and not row[clock].strip()
                    and ":" in next((value for value in row if value.strip()), "")):
                repeated_header = False
                continue
        repeated_header = False
        try:
            stamp = (epoch_seconds(row[timestamp]) if wall else
                     hw_timestamp(row[date], row[clock], args.date_order, zone))
            readings = [sensor_number(row[i]) for i in columns]
        except (ValueError, IndexError) as error:
            raise ValueError(f"{path}, row {line}: {error}") from error
        timestamps.append(stamp)
        power.extend(readings)
    stamps = np.frombuffer(timestamps, dtype=np.float64)
    if len(stamps) < 2 or np.any(np.diff(stamps) <= 0):
        raise ValueError(f"{path}: timestamps must be strictly increasing with at least two samples.")
    return Trace(path, stamps, np.frombuffer(power, dtype=np.float64).reshape(-1, len(columns)),
                 tuple(headers[i].strip() for i in columns), diagnostic_names)


def integrate(traces, start, end, max_gap):
    if not traces:
        return None, "no sensor log supplied"
    if end <= start:
        return None, "empty or reversed measurement interval"
    matches = [t for t in traces if t.timestamps[0] <= start and t.timestamps[-1] >= end]
    if len(matches) != 1:
        return None, "multiple sensor logs cover interval" if matches else "interval lacks sensor coverage"
    trace = matches[0]
    x = trace.timestamps
    left = max(0, int(np.searchsorted(x, start, side="right")) - 1)
    right = int(np.searchsorted(x, end, side="left"))
    source_t = x[left:right + 1]
    source_w = trace.watts[left:right + 1]
    gaps = np.diff(source_t)
    if gaps.max() > max_gap:
        return None, f"sensor gap exceeds {max_gap:g}s ({gaps.max():.3f}s)"
    inner = source_t[(source_t > start) & (source_t < end)]
    measured_t = np.concatenate(([start], inner, [end]))
    watts = np.column_stack([np.interp(measured_t, source_t, column) for column in source_w.T])
    integrated = np.sum((watts[1:] + watts[:-1]) * np.diff(measured_t)[:, None] / 2, axis=0)
    n_power = len(trace.columns) - len(trace.diagnostic_names)
    return {"source": str(trace.path), "columns": trace.columns, "energy_kJ": integrated[:n_power] / 1000,
            "diagnostics": {f"mean_{name}": float(value / (end - start))
                            for name, value in zip(trace.diagnostic_names, integrated[n_power:])},
            "seconds": end - start, "max_gap_seconds": float(gaps.max()),
            "interior_samples": len(inner)}, "ok"


def sensor_fields(entry, prefix):
    return {
        f"{prefix}_log": entry["source"], f"{prefix}_columns": " | ".join(entry["columns"]),
        f"{prefix}_max_gap_seconds": entry["max_gap_seconds"],
        f"{prefix}_interior_samples": entry["interior_samples"],
    }


def interpolated_utc(tick, before, after, utc_before, utc_after):
    if before == after:
        return (utc_before + utc_after) / 2
    return utc_before + (utc_after - utc_before) * (tick - before) / (after - before)


def gpu_energy_comparison(run, phases, traces, max_gap):
    row = {"model": run["model"], "seed": run["seed"], "status": "codecarbon_gpu_unavailable",
           "window_basis": None, "codecarbon_seconds": run.get("codecarbon_seconds"),
           "codecarbon_gpu_Wh": None, "hwinfo_gpu_Wh": None, "difference_Wh": None,
           "relative_difference_pct": None}
    cc_kwh = run.get("codecarbon_gpu_kWh")
    duration = row["codecarbon_seconds"]
    if run.get("codecarbon_status") != "recorded" or not all(
        isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (cc_kwh, duration)
    ):
        return row
    row["codecarbon_gpu_Wh"] = 1000 * cc_kwh

    loop = [p for p in phases if p["phase"] in ("train", "validation")]
    if not loop or any(p["sensor_status"] == "wall clock differs from monotonic clock" for p in loop):
        row["status"] = "missing phases or clock mismatch"
        return row
    loop_start = min(epoch_seconds(p["start_utc"]) for p in loop)
    loop_end = max(epoch_seconds(p["end_utc"]) for p in loop)
    markers = ("start_call", "start_return", "stop_call", "stop_return")
    keys = [f"codecarbon_{marker}_{clock}" for clock in ("utc", "monotonic") for marker in markers]
    if all(run.get(k) is not None for k in keys):
        row["window_basis"] = "codecarbon_tracker_brackets"
        utc = [epoch_seconds(run[k]) for k in keys[:4]]
        start_call, start_return, stop_call, stop_return = (run[k] for k in keys[4:])
        # CodeCarbon's duration uses the same monotonic clock. Use the midpoint of
        # possible start ticks, then map each endpoint using its local UTC brackets.
        low = max(start_call, stop_call - duration)
        high = min(start_return, stop_return - duration)
        if (not utc[0] <= utc[1] <= loop_start <= loop_end <= utc[2] <= utc[3]
                or not start_call <= start_return <= stop_call <= stop_return or high < low):
            row["status"] = "codecarbon timestamp brackets inconsistent"
            return row
        tick = (low + high) / 2
        start = interpolated_utc(tick, start_call, start_return, *utc[:2])
        end = interpolated_utc(tick + duration, stop_call, stop_return, *utc[2:])
        row["possible_start_span_seconds"] = high - low
    elif any(run.get(k) is not None for k in keys):
        row["status"] = "incomplete codecarbon timestamp brackets"
        return row
    else:
        row["window_basis"] = "first_train_to_last_validation_proxy"
        start, end = loop_start, loop_end

    row.update({
        "hwinfo_start_utc": datetime.fromtimestamp(start, timezone.utc).isoformat(),
        "hwinfo_end_utc": datetime.fromtimestamp(end, timezone.utc).isoformat(),
        "hwinfo_window_seconds": end - start,
        "window_minus_codecarbon_seconds": end - start - duration,
    })
    if abs(end - start - duration) > min(1.0, 0.01 * duration):
        row["status"] = "comparison window duration mismatch"
        return row

    integrated, row["status"] = integrate(traces, start, end, max_gap)
    if not integrated:
        return row
    hwinfo_wh = float(integrated["energy_kJ"][1]) / 3.6
    row.update({"hwinfo_gpu_Wh": hwinfo_wh, **sensor_fields(integrated, "hwinfo")})
    if hwinfo_wh <= 0:
        row["status"] = "hwinfo_gpu_zero"
        return row
    delta = row["codecarbon_gpu_Wh"] - hwinfo_wh
    row.update({"difference_Wh": delta, "relative_difference_pct": 100 * delta / hwinfo_wh})
    return row


def gpu_comparison_summary(comparisons, cfg):
    output = []
    for name in cfg["models"]:
        model_rows = [r for r in comparisons if r["model"] == name]
        valid = [r for r in model_rows if r["status"] == "ok"]
        n = len(valid)
        row = {"model": name, "planned_seeds": len(cfg["seeds"]), "completed_runs": len(model_rows),
               "paired_runs": n, "paired_seeds": " ".join(str(r["seed"]) for r in valid),
               "timestamp_bracket_pairs": sum(r["window_basis"] == "codecarbon_tracker_brackets" for r in valid),
               "legacy_proxy_pairs": sum(r["window_basis"].endswith("_proxy") for r in valid)}
        for field in ("hwinfo_gpu_Wh", "codecarbon_gpu_Wh", "difference_Wh", "relative_difference_pct"):
            values = [r[field] for r in valid]
            row[f"{field}_mean"] = float(np.mean(values)) if n else None
            row[f"{field}_sd"] = float(np.std(values, ddof=1)) if n > 1 else None
        row["mean_absolute_relative_difference_pct"] = (
            float(np.mean([abs(r["relative_difference_pct"]) for r in valid])) if n else None
        )
        output.append(row)
    return output


def session_idle(args, cfg, folder, power, wall):
    details = json_read(folder / "session.json")
    session = json_read(args.out / cfg["profile"] / "sessions" / details["file"])
    result = {"session": details["file"], "session_notes": details["notes"]}
    seed = details.get("seed")
    interval = session.get("seed_idle", {}).get(str(seed))
    if interval is None:
        interval = session
        seed = None
    if not interval.get("idle_start_utc") or not interval.get("idle_end_utc"):
        return result
    result.update({"idle_seed": seed, "idle_start_utc": interval["idle_start_utc"],
                   "idle_end_utc": interval["idle_end_utc"]})
    start, end = (epoch_seconds(result[k]) for k in ("idle_start_utc", "idle_end_utc"))
    for name, traces, gap in (("sensor", power, args.max_gap), ("wall", wall, args.wall_max_gap)):
        measurement, status = integrate(traces, start, end, gap)
        result[f"idle_{name}_status"] = status
        if measurement:
            keys = ("idle_cpu_W", "idle_gpu_W") if name == "sensor" else ("idle_wall_W",)
            mean = measurement["energy_kJ"] * 1000 / measurement["seconds"]
            result.update(dict(zip(keys, mean.tolist())))
    return result


def collect_run(args, cfg, name, seed, power, wall, phase_output):
    folder = run_folder(args.out, cfg, name, seed)
    row = json_read(folder / "completed.json")
    test_file = folder / "test_metrics.json"
    if test_file.exists():
        row.update(json_read(test_file))
    row.update(session_idle(args, cfg, folder, power, wall))
    with (folder / "phases.csv").open(encoding="utf-8", newline="") as file:
        phases = list(csv.DictReader(file))
    results = defaultdict(list)
    for phase in phases:
        start, end = map(epoch_seconds, (phase["start_utc"], phase["end_utc"]))
        base = {"model": name, "seed": seed, **phase, "sensor_window_seconds": end - start}
        seconds = float(phase["seconds"])
        if abs((end - start) - seconds) > max(0.05, seconds * 0.002):
            base.update({"sensor_status": "wall clock differs from monotonic clock",
                         "wall_status": "wall clock differs from monotonic clock"})
        else:
            integrated, base["sensor_status"] = integrate(power, start, end, args.max_gap)
            wall_integrated, base["wall_status"] = integrate(wall, start, end, args.wall_max_gap)
            if integrated:
                cpu, gpu = integrated["energy_kJ"].tolist()
                base.update({"cpu_kJ": cpu, "gpu_kJ": gpu, "cpu_gpu_kJ": cpu + gpu,
                             **integrated["diagnostics"],
                             **sensor_fields(integrated, "sensor")})
            if wall_integrated:
                base.update({"wall_kJ": float(wall_integrated["energy_kJ"][0]),
                             **sensor_fields(wall_integrated, "wall")})
        phase_output.append(base)
        results[phase["phase"]].append(base)

    for split, intervals in results.items():
        for metric in ("cpu_kJ", "gpu_kJ", "cpu_gpu_kJ", "wall_kJ"):
            present = [p[metric] for p in intervals if metric in p]
            if metric in ("cpu_gpu_kJ", "wall_kJ"):
                row[f"{split}_{metric}_covered_epochs"] = len(present)
            if len(present) == len(intervals):
                row[f"{split}_{metric}"] = sum(present)
        duration = sum(p["sensor_window_seconds"] for p in intervals)
        for field in ("mean_gpu_load_pct", "mean_gpu_temp_C", "mean_cpu_temp_C"):
            if all(field in p for p in intervals):
                row[f"{split}_{field}"] = sum(
                    p[field] * p["sensor_window_seconds"] for p in intervals
                ) / duration
        if f"{split}_cpu_gpu_kJ" in row:
            row[f"{split}_cpu_mean_W"] = 1000 * row[f"{split}_cpu_kJ"] / duration
            row[f"{split}_gpu_mean_W"] = 1000 * row[f"{split}_gpu_kJ"] / duration
            if "idle_cpu_W" in row:
                row[f"{split}_cpu_gpu_above_idle_kJ"] = (
                    row[f"{split}_cpu_gpu_kJ"] - duration * (row["idle_cpu_W"] + row["idle_gpu_W"]) / 1000
                )
        if f"{split}_wall_kJ" in row and "idle_wall_W" in row:
            row[f"{split}_wall_above_idle_kJ"] = row[f"{split}_wall_kJ"] - duration * row["idle_wall_W"] / 1000
        if f"{split}_wall_kJ" in row and f"{split}_cpu_gpu_kJ" in row and row[f"{split}_wall_kJ"] > 0:
            row[f"{split}_cpu_gpu_over_wall_ratio"] = row[f"{split}_cpu_gpu_kJ"] / row[f"{split}_wall_kJ"]
    comparison = gpu_energy_comparison(row, results["train"] + results["validation"], power, args.max_gap)
    return row, comparison
