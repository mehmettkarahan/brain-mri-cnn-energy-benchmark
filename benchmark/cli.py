"""Brain MRI CNN benchmark: cli."""

from __future__ import annotations

from .common import *
from .dataset import prepare
from .engine import run, use_split
from .evaluation import test, gradcam
from .results import analyze

def parse_args(argv=None, *, model=None, seed=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Audit image similarity and fix train/validation/test splits")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--train-dir", type=Path)
    p.add_argument("--test-dir", type=Path)
    p.add_argument("--replace-split", action="store_true",
                   help="Rebuild a prepared split, using its original dataset paths by default")
    p.add_argument("--groups-csv", type=Path, help="Optional complete original-image/patient IDs")
    p.add_argument("--confirmed-matches", type=Path,
                   help="Optional CSV of verified train/test pairs (train_path,test_path)")
    p.add_argument("--overlap-policy", choices=("exact", "perceptual"), default="exact",
                   help="exact: record approximate pairs for review; perceptual: also merge approximate pairs")
    p.add_argument("--val-fraction", type=float, default=0.20)
    p.add_argument("--split-seed", type=int, default=2026)
    p.add_argument("--hash-distance", type=int, default=4, choices=range(0, 9))
    p.set_defaults(action=prepare)

    p = sub.add_parser("use-split", help="Copy the existing study split with local image paths")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split-from", type=Path, default=REPO_ROOT)
    p.add_argument("--train-dir", type=Path, required=True)
    p.add_argument("--test-dir", type=Path, required=True)
    p.set_defaults(action=use_split)

    if model is None:
        p = sub.add_parser("run", help="Train the models on the fixed split")
    else:
        selection = f"{model}, seed {seed}" if seed is not None else model
        p = sub.add_parser("run", prog=parser.prog, allow_abbrev=False,
                           description=f"Train {selection} on the fixed split.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=("study", "smoke"), default="study",
                   help="study: full protocol; smoke: VGG16 and AlexNet, limited batches")
    if model is None:
        p.add_argument("--models", nargs="+", choices=MODELS)
    else:
        p.set_defaults(models=[model])
    if seed is None:
        p.add_argument("--seeds", type=int, nargs="+")
    else:
        p.set_defaults(seeds=[seed])
    p.add_argument("--carbon-country", default="TUR", type=str.upper,
                   help="ISO alpha-3 country of the electricity grid (default: TUR)")
    p.add_argument("--carbon-interval", type=float, default=5.0,
                   help="CodeCarbon sampling interval in seconds (default: 5)")
    p.add_argument("--order-seed", type=int, default=2026)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                   help="Batch size for train, validation and final test (default: %(default)s)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0)
    p.add_argument("--augmentation", choices=("none", "geometric"), default="none")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--idle-seconds", type=float, default=30, help="Session baseline when seed idle is disabled")
    p.add_argument("--seed-idle-seconds", type=float, default=60 if model else 0,
                   help="Idle baseline before each seed block, replacing the session baseline and "
                        "the cooldown at seed transitions. Zero disables seed baselines.")
    p.add_argument("--cooldown-seconds", type=float, default=30, help="Pause between model runs")
    p.add_argument("--session-notes", default="", help="AC/battery, power mode, cooling and ambient conditions")
    p.add_argument("--smoke-batches", type=int, default=3)
    p.add_argument("--limit-runs", type=int, default=0,
                   help="Run at most this many pending jobs, then stop. Repeat command to continue.")
    p.set_defaults(action=run)

    p = sub.add_parser("test", help="Evaluate completed study models on the official test partition")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--threads", type=int, default=0)
    p.set_defaults(action=test)

    p = sub.add_parser("gradcam", help="Render the Grad-CAM figure from the final test checkpoints")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=1, help="Training checkpoint seed (default: 1)")
    p.add_argument("--sample-seed", type=int, default=2026,
                   help="Seeded choice of the same test image per class (default: 2026)")
    p.add_argument("--threads", type=int, default=0)
    p.set_defaults(action=gradcam)

    p = sub.add_parser("analyze", help="Integrate sensor logs and produce tables and plots")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=("study", "smoke"), default="study")
    p.add_argument("--hwinfo", type=Path, action="append", default=[],
                   help="A HWiNFO sensor CSV. Repeat for additional sessions.")
    p.add_argument("--wall", type=Path, action="append", default=[], help="Optional wall meter CSV")
    p.add_argument("--sensor-tz", default="Europe/Istanbul")
    p.add_argument("--date-order", default="DMY", choices=("DMY", "MDY", "YMD"))
    p.add_argument("--cpu-column")
    p.add_argument("--gpu-column")
    p.add_argument("--gpu-load-column", help="Exact HWiNFO GPU utilization header, in percent")
    p.add_argument("--gpu-temp-column", help="Exact HWiNFO GPU temperature header, in Celsius")
    p.add_argument("--cpu-temp-column", help="Exact HWiNFO CPU temperature header, in Celsius")
    p.add_argument("--max-gap", type=float, default=2.5)
    p.add_argument("--wall-max-gap", type=float, default=2.5)
    p.set_defaults(action=analyze)

    args = parser.parse_args(argv)
    if args.command == "prepare" and (not 0 < args.val_fraction < 0.5
                                       or not 0 <= args.split_seed < 2**32):
        parser.error("Use 0 < --val-fraction < 0.5 and a 32-bit nonnegative --split-seed.")
    if args.command == "run":
        for flag in ("batch_size", "smoke_batches"):
            if getattr(args, flag) < 1:
                parser.error(f"--{flag.replace('_', '-')} must be positive.")
        for flag in ("workers", "threads", "limit_runs"):
            if getattr(args, flag) < 0:
                parser.error(f"--{flag.replace('_', '-')} must be nonnegative.")
        if args.epochs is not None and args.epochs < 1:
            parser.error("--epochs must be positive.")
        for flag in ("lr", "weight_decay", "idle_seconds", "seed_idle_seconds",
                     "cooldown_seconds", "carbon_interval"):
            val = getattr(args, flag)
            if not math.isfinite(val) or val < 0 or (flag in ("lr", "carbon_interval") and val == 0):
                parser.error(f"Invalid --{flag.replace('_', '-')}.")
        if not re.fullmatch(r"[A-Z]{3}", args.carbon_country):
            parser.error("--carbon-country must be a three-letter ISO country code.")
        if args.models and len(args.models) != len(set(args.models)):
            parser.error("--models must not repeat.")
        if args.seeds and (len(args.seeds) != len(set(args.seeds))
                           or any(s < 0 or s >= 2**32 for s in args.seeds)):
            parser.error("--seeds must be distinct 32-bit nonnegative integers.")
    if args.command in ("test", "gradcam") and args.threads < 0:
        parser.error("--threads must be nonnegative.")
    if args.command == "analyze" and any(
        not math.isfinite(v) or v <= 0 for v in (args.max_gap, args.wall_max_gap)
    ):
        parser.error("Sensor gap limits must be finite and positive.")
    args.out = args.out.resolve()
    return args


def main(argv=None, *, model=None, seed=None):
    args = parse_args(argv, model=model, seed=seed)
    try:
        with output_lock(args.out):
            args.action(args)
    except (OSError, ValueError, ImportError, KeyError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted. Completed runs remain available.", file=sys.stderr)
        return 130
    return 0
