# Brain MRI CNN Benchmark

Training energy and test accuracy for ten CNN models (five seeds each).
The models were trained from scratch on a fixed four-class MRI data split.

## Contents

- `benchmark/`: dataset preparation, training, evaluation, Grad-CAM and energy analysis.
- `study/`: model definitions, five-seed logs, test predictions, CodeCarbon outputs, and HWiNFO CPU/GPU records.
- `analysis/`: cross-model statistics, energy comparisons and Pareto results.
- `figures/`: plots and scripts (`accuracy_energy`, `pareto_frontier`, `training_validation`, `classwise_roc`, `classwise_confusion`).
- `protocol.json` and `split_manifest.csv`: recorded experiment settings and fixed split.

## Environment

Python 3.10.11 · PyTorch 2.6.0+cu118 · TorchVision 0.21.0+cu118 · CodeCarbon 3.3.2.
CUDA 11.8; NVIDIA GeForce GTX 1650 Ti. Run from the repository root.

```bash
python -m pip install torch==2.6.0+cu118 torchvision==0.21.0+cu118 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python brain_tumor_benchmark.py --help
python brain_tumor_benchmark.py analyze --out . --hwinfo data/hwinfo_cpu_gpu.csv --max-gap 3.1
```

For a new run, download the MRI data, then use the existing assignments:

```bash
python brain_tumor_benchmark.py use-split --out runs/full --train-dir data/train --test-dir data/test
python brain_tumor_benchmark.py run --out runs/full --device cuda --batch-size 8 --epochs 25 --seeds 1 2 3 4 5 --seed-idle-seconds 60
python brain_tumor_benchmark.py test --out runs/full
```

The recorded checkpoints are not included; new runs generate their own weights.
For plot regeneration, run the corresponding scripts in `figures/`.

### Original Training Script Verification

The original training script used for the 50 experimental runs is provided in `source/original_training_script.py`.

Its SHA-256 hash is:

`956f667bd3cc5784fb23929bbd07b4fb32c1c792c4e57ed7c8450206673c2e89`

This hash exactly matches the script identifier recorded in `protocol.json` and all 50 experiment completion records.

The modular implementation in the `benchmark/` directory is not byte-identical to the original training script. The original script is provided to enable verification of the recorded experimental code version.


## Data

Dataset: [Augmented Brain Tumor MRI Image Dataset](https://www.kaggle.com/datasets/hghdhygf/brain-tumor-mri-image-dataset) (S. Joshi, 2025; [DOI](https://doi.org/10.34740/KAGGLE/DS/6900133); ODC-By 1.0).
The image dataset and MRI/Grad-CAM overlays are not distributed here.
