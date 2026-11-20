"""Brain MRI CNN benchmark: common."""

from __future__ import annotations


import argparse
import contextlib
import csv
import hashlib
import io
import itertools
from importlib import import_module
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from array import array
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

VERSION = 2
BATCH_SIZE = 8
REPO_ROOT = Path(__file__).resolve().parent.parent
COMPATIBLE_TRAINING_SCRIPTS = {
    "956f667bd3cc5784fb23929bbd07b4fb32c1c792c4e57ed7c8450206673c2e89",
    "8eb68d833df95c9d64de83a20cb2cba8aa2ecb99b34fbe9d4c28e5284892a105",
    "58bad8174a9862a7ebbd17e0f82c12dd82bb4a7589c2a03aa46ba6d11432e26b",
    "c926f98acba9cec9f05cf43baf5a1e4484527ed495d1d887bd8d07a5f17b90a2",
    "fb03e326b88ae7d0bec87aa94cedfa11e7911cdee17cf1d8aa1463e04ded14ee",
    "ce4f7ee90fdf5eb7b90c7a4a17ac0d3204955407dd39da449cdc463e410a567f",
}
TRAINING_SEEDS = (1, 2, 3, 4, 5)
CLASSES = ("glioma", "meningioma", "notumor", "pituitary")
ALIASES = {
    "glioma": "glioma", "gliomatumor": "glioma",
    "meningioma": "meningioma", "meningiomatumor": "meningioma",
    "notumor": "notumor", "normal": "notumor", "healthy": "notumor",
    "pituitary": "pituitary", "pituitarytumor": "pituitary",
}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
AUGMENTATION_SUFFIX = re.compile(
    r"_(?:flipped_horizontal|flipped_vertical|rotated_90|rotated_180|rotated_270)$",
    re.IGNORECASE,
)
MODELS = (
    "AlexNet", "DarkNet19", "DenseNet121", "EfficientNetB0", "GoogLeNet",
    "MobileNetV2", "ResNet18", "ResNet34", "ResNet50", "VGG16",
)
CAM_LAYERS = {
    "AlexNet": "features.11", "DarkNet19": "features", "DenseNet121": "features",
    "EfficientNetB0": "features", "GoogLeNet": "inception5b", "MobileNetV2": "features",
    "ResNet18": "layer4", "ResNet34": "layer4", "ResNet50": "layer4", "VGG16": "features.29",
}
CLASS_TITLES = dict(zip(CLASSES, ("Glioma", "Meningioma", "No tumor", "Pituitary")))
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SPLIT_FILES = ("split_manifest.csv", "duplicate_matches.csv", "review_candidates.csv", "dataset.json")


def key(value):
    return re.sub(r"[^a-z0-9]", "", value.lower().replace("tumour", "tumor"))


def script_digest():
    sources = [*(Path(__file__).resolve().parent / f"{module}.py" for module in
                 ("common", "dataset", "engine", "evaluation", "power", "results", "cli")),
               *(REPO_ROOT / "study" / name / "model.py" for name in MODELS)]
    digest = hashlib.sha256()
    for path in sources:
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_text(encoding="utf-8-sig").encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def json_write(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def csv_write(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


@contextlib.contextmanager
def output_lock(out):
    """Release the process lock on normal exit, interruption or termination."""
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".benchmark.lock").open("a+b") as file:
        file.seek(0)
        if not file.read(1):
            file.write(b"0")
            file.flush()
        file.seek(0)
        if os.name == "nt":
            import msvcrt
            lock = lambda: msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
            unlock = lambda: msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            lock = lambda: fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlock = lambda: fcntl.flock(file.fileno(), fcntl.LOCK_UN)
        try:
            lock()
        except OSError as error:
            raise ValueError(f"Another benchmark process is using {out}") from error
        try:
            yield
        finally:
            file.seek(0)
            unlock()
