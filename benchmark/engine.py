"""Brain MRI CNN benchmark: engine."""

from __future__ import annotations

from .common import *
from .dataset import *

def epoch_pass(model, loader, criterion, device, optimizer=None, collect=False, max_batches=None):
    import torch

    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), dtype=torch.int64, device=device)
    samples = 0
    labels_out, probabilities = [], []
    profiling = max_batches is not None
    batches = loader if not profiling else itertools.islice(loader, max_batches)
    loading_s = compute_s = 0.0
    step_end = time.perf_counter()
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            if profiling:
                batch_ready = time.perf_counter()
                loading_s += batch_ready - step_end
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            n = labels.size(0)
            total_loss += loss.detach() * n
            total_correct += (logits.argmax(dim=1) == labels).sum()
            samples += n
            if collect:
                labels_out.append(labels.cpu().numpy())
                probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            if profiling:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                step_end = time.perf_counter()
                compute_s += step_end - batch_ready
    if not samples:
        raise ValueError("Encountered an empty data loader.")
    stats = {"loss": float(total_loss.item() / samples),
             "accuracy": float(total_correct.item() / samples), "samples": samples}
    if not all(math.isfinite(stats[k]) for k in ("loss", "accuracy")):
        raise ValueError("Non-finite model output. Check inputs and configuration.")
    if profiling:
        stats.update({"batch_loading_s": loading_s, "batch_transfer_and_compute_s": compute_s})
    if collect:
        return stats, np.concatenate(labels_out), np.concatenate(probabilities)
    return stats


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def carbon_time_marker(result, marker):
    result[f"codecarbon_{marker}_utc"] = utc_now()
    result[f"codecarbon_{marker}_monotonic"] = time.perf_counter()


def measure_phase(device, phase, epoch, operation):
    import torch

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = utc_now()
    clock = time.perf_counter()
    result = operation()
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - clock
    end = utc_now()
    return result, {
        "phase": phase, "epoch": epoch, "start_utc": start, "end_utc": end,
        "seconds": elapsed,
        "peak_allocated_MiB": torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None,
        "peak_reserved_MiB": torch.cuda.max_memory_reserved(device) / 2**20 if cuda else None,
    }


def plt_module():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    return plt


def training_plots(folder, history):
    plt = plt_module()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), layout="constrained")
    for ax, metric in zip(axes, ("loss", "accuracy")):
        for part in ("train", "validation"):
            ax.plot([r["epoch"] for r in history], [r[f"{part}_{metric}"] for r in history],
                    label=part.title())
        ax.set(xlabel="Epoch", ylabel=metric.capitalize())
        ax.legend()
    fig.savefig(folder / "training.png", dpi=300)
    plt.close(fig)


def score_test(folder, records, labels, probs):
    from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score, classification_report,
                                 confusion_matrix, matthews_corrcoef, roc_curve)

    order = list(range(len(CLASSES)))
    if set(labels.tolist()) != set(order):
        raise ValueError("Every class must be represented in the test set to report multiclass ROC.")
    predicted = probs.argmax(axis=1)
    cm = confusion_matrix(labels, predicted, labels=order)
    report = classification_report(labels, predicted, labels=order, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "mcc": float(matthews_corrcoef(labels, predicted)),
    }
    for title, prefix in (("macro avg", "macro"), ("weighted avg", "weighted")):
        for k in ("precision", "recall", "f1-score"):
            metrics[f"{prefix}_{k.replace('-', '_')}"] = float(report[title][k])
    for label in CLASSES:
        for metric in ("precision", "recall", "f1-score"):
            metrics[f"{label}_{metric.replace('-', '_')}"] = float(report[label][metric])

    plt = plt_module()
    fig, ax = plt.subplots(figsize=(5.8, 4.8), layout="constrained")
    img = ax.imshow(cm, cmap="Blues")
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, str(cm[i, j]), va="center", ha="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(xticks=order, xticklabels=CLASSES, yticks=order, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="True class")
    ax.tick_params(axis="x", rotation=20)
    fig.colorbar(img, ax=ax, label="Images")
    fig.savefig(folder / "confusion_matrix.png", dpi=300)
    plt.close(fig)
    csv_write(folder / "confusion_matrix.csv", [
        {"true_class": label, **dict(zip(CLASSES, cm[i].tolist()))} for i, label in enumerate(CLASSES)
    ])
    csv_write(folder / "predictions.csv", [
        {"path": record["path"], "group_id": record["group_id"], "true": CLASSES[actual],
         "predicted": CLASSES[pred], **{f"p_{c}": float(p) for c, p in zip(CLASSES, scores)}}
        for record, actual, pred, scores in zip(records, labels, predicted, probs)
    ])

    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    for i, label in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(labels == i, probs[:, i])
        metrics[f"auc_{label}"] = float(auc(fpr, tpr))
        ax.plot(fpr, tpr, label=f"{label} ({metrics[f'auc_{label}']:.4f})")
    metrics["macro_auc"] = float(np.mean([metrics[f"auc_{c}"] for c in CLASSES]))
    ax.plot([0, 1], [0, 1], linestyle=":", color="gray")
    ax.set(xlabel="False positive rate", ylabel="True positive rate")
    ax.legend(loc="lower right")
    fig.savefig(folder / "roc.png", dpi=300)
    plt.close(fig)
    csv_write(folder / "classification_report.csv", [
        {"label": label, **{k: f"{v:.4f}" for k, v in report[label].items()}}
        for label in (*CLASSES, "macro avg", "weighted avg")
    ])
    return metrics


@contextlib.contextmanager
def track_carbon(folder, name, seed, settings):
    # Keep the published raw CSV specific to the completed attempt.
    with tempfile.TemporaryDirectory(prefix=".codecarbon-", dir=folder) as temporary:
        with codecarbon_attempt(Path(temporary), name, seed, settings) as result:
            yield result
        (Path(temporary) / "codecarbon_emissions.csv").replace(folder / "codecarbon_emissions.csv")
        (Path(temporary) / "codecarbon_summary.json").replace(folder / "codecarbon_summary.json")


@contextlib.contextmanager
def codecarbon_attempt(folder, name, seed, settings):
    from codecarbon import OfflineEmissionsTracker
    from codecarbon.output_methods.base_output import OutputMethod

    csv_name = "codecarbon_emissions.csv"
    tracker = OfflineEmissionsTracker(
        project_name=f"brain_mri_{name}_seed_{seed}",
        country_iso_code=settings["country"], region=None, cloud_provider=None,
        cloud_region=None, country_2letter_iso_code=None, electricitymaps_api_token=None,
        measure_power_secs=settings["interval_seconds"], tracking_mode="machine",
        output_dir=str(folder), output_file=csv_name, output_methods=[OutputMethod.CSV],
        output_handlers=[], emissions_endpoint=None, on_csv_write="update", pue=1.0,
        gpu_ids=None, force_cpu_power=None, force_ram_power=None,
        force_carbon_intensity_g_co2e_kwh=None, log_level="warning",
    )
    result = {}
    try:
        carbon_time_marker(result, "start_call")
        tracker.start()
        carbon_time_marker(result, "start_return")
        yield result
    except BaseException:
        # Preserve the training exception if tracker cleanup also fails.
        with contextlib.suppress(Exception):
            tracker.stop()
        raise
    carbon_time_marker(result, "stop_call")
    tracker.stop()
    carbon_time_marker(result, "stop_return")
    data = getattr(tracker, "final_emissions_data", None)
    if data is None or not (folder / csv_name).is_file():
        raise RuntimeError("CodeCarbon did not produce a final result. Check the warnings above.")
    values = {
        "codecarbon_kgCO2e": data.emissions, "codecarbon_energy_kWh": data.energy_consumed,
        "codecarbon_cpu_kWh": data.cpu_energy, "codecarbon_gpu_kWh": data.gpu_energy,
        "codecarbon_ram_kWh": data.ram_energy, "codecarbon_seconds": data.duration,
        "codecarbon_gpu_count": data.gpu_count,
    }
    if (any(not math.isfinite(float(v)) or v < 0 for v in values.values())
            or data.duration <= 0 or data.energy_consumed <= 0):
        raise RuntimeError("CodeCarbon returned an invalid final measurement.")
    if str(data.country_iso_code).upper() != settings["country"]:
        raise RuntimeError("CodeCarbon returned a different electricity-grid country.")
    result.update(values)
    result["codecarbon_gCO2e"] = 1000 * data.emissions
    result["codecarbon_country"] = data.country_iso_code
    result["codecarbon_gpu_model"] = data.gpu_model
    result["codecarbon_status"] = ("gpu_unavailable" if settings["cuda_run"] and
                                   (data.gpu_count == 0 or data.gpu_energy <= 0)
                                   else "recorded")
    if result["codecarbon_status"] == "gpu_unavailable":
        print("Warning: CodeCarbon did not record usable GPU energy. This is a partial "
              "estimate. Inspect the HWiNFO GPU readings.", file=sys.stderr, flush=True)
    json_write(folder / "codecarbon_summary.json", {
        **result, "scope": settings["scope"], "settings": settings,
        "raw": asdict(data),
    })


def train_epochs(name, seed, cfg, device, folder, model, loaders, optimizer, scheduler, criterion):
    history, phases = [], []
    for epoch in range(1, cfg["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        train, mark = measure_phase(device, "train", epoch, lambda: epoch_pass(
            model, loaders["train"], criterion, device, optimizer, max_batches=cfg["max_batches"]
        ))
        phases.append(mark)
        val, mark = measure_phase(device, "validation", epoch, lambda: epoch_pass(
            model, loaders["validation"], criterion, device, max_batches=cfg["max_batches"]
        ))
        phases.append(mark)
        scheduler.step()
        history.append({
            "epoch": epoch, "learning_rate": lr, "train_seconds": phases[-2]["seconds"],
            "validation_seconds": mark["seconds"],
            **{f"train_{k}": v for k, v in train.items()},
            **{f"validation_{k}": v for k, v in val.items()},
        })
        csv_write(folder / "epochs.csv", history)
        csv_write(folder / "phases.csv", phases)
        print(f"{name} seed={seed} {epoch}/{cfg['epochs']} | "
              f"train {train['accuracy']:.4f} | val {val['accuracy']:.4f} | "
              f"{history[-1]['train_seconds']:.1f}s train", flush=True)
    return history, phases


def train_run(name, seed, cfg, device, folder, rows, roots):
    import torch
    from torch import nn

    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    loaders = make_loaders(rows, roots, cfg, seed, device.type == "cuda")
    model = build_model(name, len(CLASSES)).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    trainable_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    criterion = nn.CrossEntropyLoss()

    with track_carbon(folder, name, seed, cfg["codecarbon"]) as carbon:
        history, phases = train_epochs(
            name, seed, cfg, device, folder, model, loaders, optimizer, scheduler, criterion
        )

    # Fixed final epoch across models. Validation and test never select a checkpoint.
    training_plots(folder, history)
    result = {"model": name, "seed": seed, "parameter_count": parameters,
              "trainable_parameter_count": trainable_parameters,
              "training_seconds": sum(r["seconds"] for r in phases if r["phase"] == "train"),
              "validation_seconds": sum(r["seconds"] for r in phases if r["phase"] == "validation"),
              "train_peak_allocated_MiB": max(r["peak_allocated_MiB"] for r in phases
                                              if r["phase"] == "train") if device.type == "cuda" else None,
              "train_peak_reserved_MiB": max(r["peak_reserved_MiB"] for r in phases
                                             if r["phase"] == "train") if device.type == "cuda" else None}
    if cfg["profile"] == "study":
        # This checkpoint is the only input to the separately invoked final test.
        weights = folder / "final_weights.pt"
        tmp = folder / "final_weights.pt.tmp"
        torch.save(model.state_dict(), tmp)
        tmp.replace(weights)
    json_write(folder / "completed.json", {
        **result, **carbon, "training_script_sha256": cfg["script_sha256"],
    })


def dataset_records(out, verify=False):
    dataset = json_read(out / "dataset.json")
    manifest = out / "split_manifest.csv"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != dataset["manifest_sha256"]:
        raise ValueError("The split manifest changed since prepare.")
    roots = {source: out / root for source, root in dataset["roots"].items()}
    with manifest.open(encoding="utf-8", newline="") as file:
        manifest_rows = list(csv.DictReader(file))
    if verify:
        for row in manifest_rows:
            path = roots[row["source"]] / row["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Image changed since preparation: {path}")
    rows = {split: [r for r in manifest_rows if r["split"] == split]
            for split in ("train", "validation", "test")}
    return dataset, roots, rows


def use_split(args):
    destination = args.out / "dataset.json"
    manifest_path = args.out / "split_manifest.csv"
    if destination.exists() or any((args.out / name).exists() for name in (
        "protocol.json", "smoke_protocol.json", "test_protocol.json", "study", "smoke",
    )):
        raise ValueError("Choose a new --out directory for the fixed study split.")
    dataset = json_read(args.split_from / "dataset.json")
    manifest = (args.split_from / "split_manifest.csv").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != dataset["manifest_sha256"]:
        raise ValueError("The source split manifest does not match dataset.json.")
    roots = {"train": args.train_dir.resolve(), "test": args.test_dir.resolve()}
    for kind, path in roots.items():
        if not path.is_dir():
            raise ValueError(f"The {kind} image directory does not exist: {path}")
    with tempfile.TemporaryDirectory(prefix=".split-", dir=args.out) as work:
        staged = Path(work)
        (staged / manifest_path.name).write_bytes(manifest)
        dataset["roots"] = {kind: str(path) for kind, path in roots.items()}
        json_write(staged / destination.name, dataset)
        (staged / manifest_path.name).replace(manifest_path)
        (staged / destination.name).replace(destination)
    print(f"Study split copied to {args.out}.")


def resolve_device(name):
    import torch

    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Install a CUDA build of PyTorch and check the NVIDIA "
                         "driver. Use --device cpu only for an explicit CPU experiment.")
    return torch.device("cuda:0" if name == "cuda" else "cpu")


def run_folder(out, cfg, name, seed):
    return out / cfg["profile"] / name / f"seed_{seed}"


def planned_runs(cfg):
    for seed in cfg["seeds"]:
        names = cfg["models"].copy()
        random.Random(cfg["order_seed"] + seed).shuffle(names)
        for name in names:
            yield name, seed


def record_idle(seconds, label, interval, metadata, log):
    print(f"Recording {seconds:g}s of idle baseline {label}. Keep the sensor logger running.",
          flush=True)
    interval["idle_start_utc"] = utc_now()
    time.sleep(seconds)
    interval["idle_end_utc"] = utc_now()
    json_write(log, metadata)


def run(args):
    if not (args.out / "dataset.json").is_file():
        raise ValueError("Run prepare before training.")
    import torch
    import torchvision

    device = resolve_device(args.device)
    try:
        from codecarbon import OfflineEmissionsTracker  # Verify availability before starting a run.
    except ImportError as error:
        raise RuntimeError("Install CodeCarbon in this Python environment: "
                           "python -m pip install codecarbon==3.3.2") from error
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(args.deterministic)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = args.deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.threads:
        torch.set_num_threads(args.threads)
    dataset, roots, rows = dataset_records(args.out, verify=True)
    # Keep the official test partition out of the training loaders entirely.
    rows.pop("test")
    cfg = {
        "version": VERSION, "script_sha256": script_digest(),
        "manifest_sha256": dataset["manifest_sha256"], "profile": args.profile,
        "models": args.models if args.models else (list(MODELS) if args.profile == "study"
                                                     else ["AlexNet", "VGG16"]),
        "seeds": args.seeds if args.seeds else (list(TRAINING_SEEDS) if args.profile == "study" else [1]),
        "epochs": args.epochs if args.epochs is not None else (25 if args.profile == "study" else 1),
        "max_batches": None if args.profile == "study" else args.smoke_batches,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "augmentation": args.augmentation, "workers": args.workers, "order_seed": args.order_seed,
        "deterministic": args.deterministic, "device": str(device),
        "input_size": [224, 224], "optimizer": "Adam", "loss": "CrossEntropyLoss",
        "scheduler": {"type": "StepLR", "step_size": 7, "gamma": 0.1},
        "weights": None, "selection": "fixed final epoch",
        "precision": "float32, TF32 disabled", "cooldown_seconds": args.cooldown_seconds,
        "codecarbon": {
            "version": version("codecarbon"), "country": args.carbon_country,
            "interval_seconds": args.carbon_interval, "tracking_mode": "machine", "pue": 1.0,
            "scope": "training and validation epoch loop; excludes setup, final test and Grad-CAM",
            "cuda_run": device.type == "cuda",
        },
        "preprocessing": {"resize": [224, 224], "convert_to": "RGB",
                          "normalization_mean": list(IMAGENET_MEAN),
                          "normalization_std": list(IMAGENET_STD)},
        "shuffle": {"train": True, "validation": False, "test": False},
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
        "platform": platform.platform(), "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "gpu_total_MiB": (torch.cuda.get_device_properties(device).total_memory / 2**20
                          if device.type == "cuda" else None),
    }
    if args.seed_idle_seconds:
        cfg["seed_idle_seconds"] = args.seed_idle_seconds
    config = args.out / ("protocol.json" if cfg["profile"] == "study" else "smoke_protocol.json")
    if config.exists():
        saved = json_read(config)
        comparable = saved
        if saved.get("script_sha256") in COMPATIBLE_TRAINING_SCRIPTS:
            comparable = {**saved, "script_sha256": cfg["script_sha256"]}
        if comparable != cfg:
            raise ValueError("This output already has a different protocol. Resume with identical "
                             "settings and script or prepare a separate --out for the new experiment.")
    else:
        json_write(config, cfg)

    jobs = [(n, s) for n, s in planned_runs(cfg)
            if not (run_folder(args.out, cfg, n, s) / "completed.json").exists()]
    if not jobs:
        print("All scheduled runs are complete.")
        return
    if args.limit_runs:
        jobs = jobs[:args.limit_runs]
    session = args.out / cfg["profile"] / "sessions"
    session.mkdir(parents=True, exist_ok=True)
    log = session / (str(time.time_ns()) + ".json")
    metadata = {"profile": cfg["profile"], "notes": args.session_notes, "idle_start_utc": None,
                "idle_end_utc": None, "seed_idle": {},
                "jobs": [{"model": n, "seed": s} for n, s in jobs]}
    json_write(log, metadata)
    if args.idle_seconds and not args.seed_idle_seconds:
        record_idle(args.idle_seconds, "before the session", metadata, metadata, log)
    previous_seed = None
    for name, seed in jobs:
        if seed != previous_seed and args.seed_idle_seconds:
            interval = metadata["seed_idle"].setdefault(str(seed), {})
            record_idle(args.seed_idle_seconds, f"before seed {seed}", interval, metadata, log)
        elif previous_seed is not None and args.cooldown_seconds:
            time.sleep(args.cooldown_seconds)
        previous_seed = seed
        folder = run_folder(args.out, cfg, name, seed)
        folder.mkdir(parents=True, exist_ok=True)
        json_write(folder / "session.json", {
            "file": log.name, "notes": args.session_notes, "seed": seed,
        })
        try:
            train_run(name, seed, cfg, device, folder, rows, roots)
        except torch.cuda.OutOfMemoryError as error:
            raise ValueError(f"CUDA out of memory for {name}, seed {seed}, batch {cfg['batch_size']}. "
                             "Try a smaller common batch size in a separate output directory. "
                             "Use the same batch size for all compared models.") from error
        print(f"Completed {name} seed={seed}.", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"Completed {len(jobs)} scheduled runs. You can stop this session's sensor log.", flush=True)
