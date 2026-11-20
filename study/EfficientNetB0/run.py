"""Train EfficientNetB0 across the study seeds using the benchmark protocol."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from brain_tumor_benchmark import main


if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]], model="EfficientNetB0"))
