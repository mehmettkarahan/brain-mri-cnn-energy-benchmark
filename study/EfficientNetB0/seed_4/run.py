"""Train EfficientNetB0 with seed 4 using the benchmark protocol."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from brain_tumor_benchmark import main


if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]], model="EfficientNetB0", seed=4))
