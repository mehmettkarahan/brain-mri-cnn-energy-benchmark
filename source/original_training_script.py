#!/usr/bin/env python3
"""Brain MRI CNN benchmark. Python 3.10+.

Install torch and torchvision for your device, then:
  python -m pip install numpy scipy scikit-learn pillow matplotlib tzdata codecarbon==3.3.2

Example (Windows, paths in quotes):
  python brain_tumor_benchmark.py prepare --train-dir "C:\\MRI\\Train" --test-dir "C:\\MRI\\Test" --out benchmark
  python brain_tumor_benchmark.py run --out benchmark --device cuda --batch-size 8 --epochs 25 --seeds 1 2 3 4 5 --seed-idle-seconds 60
  python brain_tumor_benchmark.py test --out benchmark
  python brain_tumor_benchmark.py gradcam --out benchmark --seed 1
  python brain_tumor_benchmark.py analyze --out benchmark --hwinfo "C:\\logs\\benchmark.csv"

Start HWiNFO Sensors logging before 'run' and stop it after the last run.
Use roughly 1000 ms polling, AC power and a fixed power/fan profile.
One HWiNFO CSV can cover the entire five-seed study, including idle periods.
If a study is resumed with a new log, repeat --hwinfo at analysis.
The power logger and Python must use synchronized clocks. HWiNFO local time
defaults to Europe/Istanbul and day-month-year. Change with --sensor-tz and
--date-order as needed. CPU and GPU column names can be set explicitly.
Optional wall meter CSV: timestamp,wall_W (ISO 8601 timestamps with offsets).
Optional groups CSV: source,path,group_id, with source train or test and
path relative to its corresponding directory. Supply all files and use
the same group_id across directories for the same patient or original scan.
See 'prepare --help', 'run --help' and 'analyze --help' for options.
Preparation groups known filename variants and exact pixel matches. Direct
perceptual train/test matches are saved for review without changing the split.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import itertools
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
# Earlier compatible revisions, including the byte-level hashes used before normalization.
COMPATIBLE_TRAINING_SCRIPTS = {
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
MODELS = {
    "AlexNet": "alexnet", "DarkNet19": None, "DenseNet121": "densenet121",
    "EfficientNetB0": "efficientnet_b0", "GoogLeNet": None,
    "MobileNetV2": "mobilenet_v2", "ResNet18": "resnet18",
    "ResNet34": "resnet34", "ResNet50": "resnet50", "VGG16": "vgg16",
}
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
    source = Path(__file__).read_text(encoding="utf-8-sig")
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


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


def scan_images(roots):
    records = []
    for source, root in roots.items():
        counts = Counter()
        for folder in sorted(root.iterdir()):
            if not folder.is_dir():
                continue
            paths = sorted(p for p in folder.rglob("*") if p.is_file()
                           and p.suffix.lower() in EXTENSIONS)
            if not paths:
                continue
            label = ALIASES.get(key(folder.name))
            if label is None:
                raise ValueError(f"Unknown class folder: {folder}. Point to the parent of the four class folders.")
            for path in paths:
                records.append({"source": source, "path": path.relative_to(root).as_posix(), "label": label})
                counts[label] += 1
        if set(counts) != set(CLASSES):
            raise ValueError(f"{root}: expected four nonempty class folders. Found {dict(counts)}")
    return records


class Groups:
    def __init__(self, size):
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, node):
        while node != self.parent[node]:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node

    def merge(self, left, right):
        left, right = self.find(left), self.find(right)
        if left == right:
            return
        if self.size[left] < self.size[right]:
            left, right = right, left
        self.parent[right] = left
        self.size[left] += self.size[right]


def supplied_groups(path, records, groups):
    indices = {(r["source"], r["path"]): i for i, r in enumerate(records)}
    seen = set()
    first = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            identity = (row.get("source", "").strip().lower(),
                        row.get("path", "").strip().replace("\\", "/"))
            group = row.get("group_id", "").strip()
            if identity not in indices or not group or identity in seen:
                raise ValueError(f"Invalid or repeated groups CSV row: {identity!r}")
            index = indices[identity]
            groups.merge(index, first.setdefault(group, index))
            seen.add(identity)
    if len(seen) != len(records):
        raise ValueError("Groups CSV must identify every training and test image.")


def image_variants(image):
    flipped = np.fliplr(image)
    return [np.rot90(base, turns) for base in (image, flipped) for turns in range(4)]


def filename_family(row):
    path = Path(row["path"])
    return (row["source"], row["label"], path.parent.as_posix(),
            AUGMENTATION_SUFFIX.sub("", path.stem).casefold())


def group_filename_variants(records, groups):
    first = {}
    matches = []
    for i, row in enumerate(records):
        if row["source"] != "train":
            continue
        prior = first.setdefault(filename_family(row), i)
        if i != prior:
            groups.merge(prior, i)
            matches.append((prior, i, "augmentation_filename_family", None))
    return matches


def image_audit(records, roots, groups, threshold, merge_perceptual):
    """Find exact and likely rotation/flip copies, including JPEG re-encodes."""
    from PIL import Image, ImageOps
    from scipy.fft import dctn

    # A pair within the Hamming threshold shares at least one of these bands.
    edges = np.linspace(0, 64, threshold + 2, dtype=int)
    bands = [(int(lo), (1 << int(hi - lo)) - 1) for lo, hi in zip(edges, edges[1:])]
    buckets = defaultdict(list)
    exact = {}
    small_images = []
    matches = []
    review = {}
    for i, row in enumerate(records):
        path = roots[row["source"]] / row["path"]
        try:
            raw = path.read_bytes()
            row["sha256"] = hashlib.sha256(raw).hexdigest()
            with Image.open(io.BytesIO(raw)) as image:
                gray = ImageOps.exif_transpose(image).convert("L")
                square = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS))
                original = np.asarray(gray)
        except (OSError, ValueError) as error:
            raise ValueError(f"Cannot read image {path}: {error}") from error

        small_images.append(square)
        exact_id = min(hashlib.sha256(str(v.shape).encode() + v.tobytes()).digest()
                       for v in image_variants(original))
        prior = exact.get(exact_id)
        if prior is not None:
            if records[prior]["label"] != row["label"]:
                raise ValueError(f"Exact/rotated duplicate with conflicting labels: "
                                 f"{records[prior]['path']} and {row['path']}")
            groups.merge(i, prior)
            matches.append((prior, i, "identical_pixels_up_to_rotation_or_flip", 0))
        else:
            exact[exact_id] = i
        if (i + 1) % 2000 == 0:
            print(f"Audited {i + 1}/{len(records)} images", flush=True)
        if prior is not None and (merge_perceptual or row["source"] == "train"):
            continue

        variants = image_variants(square)
        hashes = []
        for v in variants:
            low = dctn(v.astype(np.float32), norm="ortho")[:8, :8].ravel()
            bits = low > np.median(low[1:])
            bits[0] = False
            hashes.append(int.from_bytes(np.packbits(bits).tobytes(), "big"))
        current = hashes[0]
        candidates = set()
        if merge_perceptual or row["source"] == "test":
            for band, (offset, mask) in enumerate(bands):
                candidates.update(buckets.get((band, (current >> offset) & mask), ()))
        for previous, orientation, previous_hash in sorted(candidates):
            prior_row = records[previous]
            if not merge_perceptual and prior_row["source"] == row["source"]:
                continue
            if groups.find(i) == groups.find(previous):
                continue
            distance = (current ^ previous_hash).bit_count()
            if distance > threshold:
                continue
            variant = image_variants(small_images[previous])[orientation]
            thumbnail_difference = float(np.abs(square.astype(np.int16) - variant).mean())
            if thumbnail_difference > 9.0:
                continue
            if merge_perceptual:
                groups.merge(i, previous)
                matches.append((previous, i, "perceptual_hash_and_pixel_distance", distance))
            else:
                train, test = (previous, i) if row["source"] == "test" else (i, previous)
                identity = (filename_family(records[train]), test)
                candidate = (thumbnail_difference, distance, train, test)
                if identity not in review or candidate < review[identity]:
                    review[identity] = candidate
        if merge_perceptual or row["source"] == "train":
            for orientation, value in enumerate(hashes):
                for band, (offset, mask) in enumerate(bands):
                    buckets[band, (value >> offset) & mask].append((i, orientation, value))
    return matches, sorted(review.values(), key=lambda match: (match[0], match[1], match[2], match[3]))


def apply_confirmed_matches(path, records, groups):
    indices = {(r["source"], r["path"]): i for i, r in enumerate(records)}
    matches = []
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"train_path", "test_path"}.issubset(reader.fieldnames or []):
            raise ValueError("Confirmed matches CSV requires train_path and test_path columns.")
        seen = set()
        for line, row in enumerate(reader, start=2):
            paths = tuple((row[field] or "").strip().replace("\\", "/")
                          for field in ("train_path", "test_path"))
            if paths in seen:
                continue
            train = indices.get(("train", paths[0]))
            test = indices.get(("test", paths[1]))
            if train is None or test is None:
                raise ValueError(f"{path}, row {line}: pair does not refer to existing train/test files.")
            seen.add(paths)
            groups.merge(train, test)
            matches.append((train, test, "confirmed_train_test_pair", None))
    return matches


def prepare(args):
    out = args.out
    previous = out / "dataset.json"
    if args.replace_split:
        if not previous.is_file():
            raise ValueError("No prepared split exists to replace. Run prepare with both data paths.")
        if any((out / name).exists() for name in
               ("protocol.json", "smoke_protocol.json", "test_protocol.json", "study", "smoke")):
            raise ValueError("This directory already has experiment outputs. Prepare the revised "
                             "split in a new --out directory.")
        old = json_read(previous)
        if not args.train_dir:
            args.train_dir = Path(old["roots"]["train"])
        if not args.test_dir:
            args.test_dir = Path(old["roots"]["test"])
    elif previous.exists() or (out / "protocol.json").exists():
        raise ValueError("A split already exists. Use --replace-split or choose a new --out.")
    if not args.train_dir or not args.test_dir:
        raise ValueError("Provide --train-dir and --test-dir for the initial split.")

    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=out) as work:
        staged = Path(work)
        counts = build_split(args, staged)
        backup = staged / "old"
        backup.mkdir()
        for name in SPLIT_FILES:
            if (out / name).exists():
                shutil.copy2(out / name, backup / name)
        published = []
        try:
            for name in SPLIT_FILES:
                (staged / name).replace(out / name)
                published.append(name)
        except (OSError, KeyboardInterrupt):
            for name in reversed(published):
                if (backup / name).exists():
                    (backup / name).replace(out / name)
                else:
                    (out / name).unlink()
            raise

    print(json.dumps(counts, indent=2))
    if not args.groups_csv:
        print("No patient IDs supplied. This split does not establish patient independence.")
    if args.overlap_policy == "exact":
        print("Review unconfirmed train/test candidates in review_candidates.csv.")


def build_split(args, out):
    from sklearn.model_selection import StratifiedGroupKFold

    roots = {"train": args.train_dir.resolve(), "test": args.test_dir.resolve()}
    if any(not root.is_dir() for root in roots.values()):
        raise ValueError(f"Both data paths must be existing folders: {roots}")
    if roots["train"] == roots["test"] or any(
        x in y.parents for x, y in (tuple(roots.values()), tuple(reversed(roots.values())))
    ):
        raise ValueError("The training and test folders must be separate, non-nested folders.")
    records = scan_images(roots)
    groups = Groups(len(records))
    if args.groups_csv:
        supplied_groups(args.groups_csv, records, groups)
    matches = group_filename_variants(records, groups)
    pixel_matches, review = image_audit(records, roots, groups, args.hash_distance,
                                       args.overlap_policy == "perceptual")
    matches.extend(pixel_matches)
    if args.confirmed_matches:
        matches.extend(apply_confirmed_matches(args.confirmed_matches, records, groups))
    test_groups = {groups.find(i) for i, row in enumerate(records) if row["source"] == "test"}
    dev = []
    for i, row in enumerate(records):
        row["group_id"] = groups.find(i)
        if row["source"] == "test":
            row["split"] = "test"
        elif row["group_id"] in test_groups:
            row["split"] = "quarantined_test_overlap"
        else:
            dev.append(i)

    labels = np.array([records[i]["label"] for i in dev])
    dev_groups = np.array([records[i]["group_id"] for i in dev])
    target = Counter(labels.tolist())
    smallest = min(len(set(dev_groups[labels == label])) for label in CLASSES)
    folds = min(round(1 / args.val_fraction), smallest)
    if folds < 2:
        raise ValueError("Too few independent groups per class after the overlap check.")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=args.split_seed)
    best = None
    for tr, va in splitter.split(np.zeros(len(dev)), labels, dev_groups):
        counts = Counter(labels[va].tolist())
        if set(counts) != set(CLASSES) or set(labels[tr]) != set(CLASSES):
            continue
        deviation = sum(abs(counts[c] / target[c] - args.val_fraction) for c in CLASSES)
        if best is None or deviation < best[0]:
            best = (deviation, tr, va)
    if best is None:
        raise ValueError("Cannot form train and validation sets with all classes and no group overlap.")
    for name, indices in zip(("train", "validation"), best[1:]):
        for j in indices:
            records[dev[j]]["split"] = name

    csv_write(out / "split_manifest.csv", records)
    csv_write(out / "duplicate_matches.csv", [
        {"source_a": records[a]["source"], "path_a": records[a]["path"],
         "source_b": records[b]["source"], "path_b": records[b]["path"],
         "class_a": records[a]["label"], "class_b": records[b]["label"],
         "method": kind, "hash_distance": distance}
        for a, b, kind, distance in matches
    ], ["source_a", "path_a", "source_b", "path_b", "class_a", "class_b", "method", "hash_distance"])
    csv_write(out / "review_candidates.csv", [
        {"train_path": records[tr]["path"], "test_path": records[te]["path"],
         "train_class": records[tr]["label"], "test_class": records[te]["label"],
         "hash_distance": distance, "thumbnail_mean_abs_difference": round(difference, 6)}
        for difference, distance, tr, te in review
        if records[tr]["split"] != "quarantined_test_overlap"
    ], ["train_path", "test_path", "train_class", "test_class", "hash_distance",
        "thumbnail_mean_abs_difference"])
    counts = {}
    for split in ("train", "validation", "test", "quarantined_test_overlap"):
        rows = [r for r in records if r["split"] == split]
        counts[split] = {"images": len(rows), "groups": len({r["group_id"] for r in rows}),
                         "by_class": dict(Counter(r["label"] for r in rows))}
    json_write(out / "dataset.json", {
        "roots": {name: str(root) for name, root in roots.items()},
        "manifest_sha256": hashlib.sha256((out / "split_manifest.csv").read_bytes()).hexdigest(),
        "source_counts": dict(Counter(row["source"] for row in records)),
        "counts": counts, "split_seed": args.split_seed, "target_val_fraction": args.val_fraction,
        "provided_group_ids": bool(args.groups_csv),
        "duplicate_audit": {"overlap_policy": args.overlap_policy,
                            "max_phash_hamming_distance": args.hash_distance,
                            "max_thumbnail_mean_absolute_difference": 9.0,
                            "logged_matches": len(matches),
                            "match_counts_by_method": dict(Counter(kind for _, _, kind, _ in matches)),
                            "unconfirmed_direct_candidates": sum(
                                records[tr]["split"] != "quarantined_test_overlap"
                                for _, _, tr, _ in review
                            ),
                            "cross_label_matches": sum(records[a]["label"] != records[b]["label"]
                                                       for a, b, _, _ in matches)},
        "limitation": "Image matching does not establish patient independence. The official test set "
                      "stays intact. Check unresolved perceptual candidates and original provenance.",
    })
    return counts


@dataclass
class ImageDataset:
    records: list
    roots: dict
    transform: object

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        from PIL import Image, ImageOps
        row = self.records[index]
        with Image.open(self.roots[row["source"]] / row["path"]) as image:
            tensor = self.transform(ImageOps.exif_transpose(image).convert("RGB"))
        return tensor, CLASSES.index(row["label"])


def seed_worker(worker_id):
    import torch
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_model(name, num_classes):
    import torch
    from torch import nn
    from torchvision import models

    if MODELS[name]:
        return getattr(models, MODELS[name])(weights=None, num_classes=num_classes)

    # These two definitions mirror the standalone implementations in the supplied ZIP.
    class Inception(nn.Module):
        def __init__(self, in_channels, n1x1, n3x3red, n3x3, n5x5red, n5x5, pool_proj):
            super().__init__()
            self.b1 = nn.Sequential(nn.Conv2d(in_channels, n1x1, 1), nn.BatchNorm2d(n1x1), nn.ReLU(inplace=True))
            self.b2 = nn.Sequential(nn.Conv2d(in_channels, n3x3red, 1), nn.BatchNorm2d(n3x3red), nn.ReLU(inplace=True),
                                    nn.Conv2d(n3x3red, n3x3, 3, padding=1), nn.BatchNorm2d(n3x3), nn.ReLU(inplace=True))
            self.b3 = nn.Sequential(nn.Conv2d(in_channels, n5x5red, 1), nn.BatchNorm2d(n5x5red), nn.ReLU(inplace=True),
                                    nn.Conv2d(n5x5red, n5x5, 5, padding=2), nn.BatchNorm2d(n5x5), nn.ReLU(inplace=True))
            self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), nn.Conv2d(in_channels, pool_proj, 1),
                                    nn.BatchNorm2d(pool_proj), nn.ReLU(inplace=True))
        def forward(self, x):
            return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1)


    class GoogLeNet(nn.Module):
        def __init__(self, num_classes=4):
            super().__init__()
            self.conv1 = nn.Sequential(nn.Conv2d(3, 64, 7, stride=2, padding=3), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1))
            self.conv2 = nn.Sequential(nn.Conv2d(64, 64, 1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                       nn.Conv2d(64, 192, 3, padding=1), nn.BatchNorm2d(192), nn.ReLU(inplace=True), nn.MaxPool2d(3, stride=2, padding=1))
            self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
            self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
            self.maxpool3 = nn.MaxPool2d(3, stride=2, padding=1)
            self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
            self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
            self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
            self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
            self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
            self.maxpool4 = nn.MaxPool2d(3, stride=2, padding=1)
            self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
            self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.dropout = nn.Dropout(0.4)
            self.fc = nn.Linear(1024, num_classes)
        def forward(self, x):
            x = self.conv2(self.conv1(x))
            x = self.maxpool3(self.inception3b(self.inception3a(x)))
            x = self.inception4c(self.inception4b(self.inception4a(x)))
            x = self.maxpool4(self.inception4e(self.inception4d(x)))
            x = self.inception5b(self.inception5a(x))
            x = torch.flatten(self.avgpool(x), 1)
            return self.fc(self.dropout(x))

    class DarkNet19(nn.Module):
        def __init__(self, num_classes=4):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.LeakyReLU(0.1, inplace=True), nn.MaxPool2d(2, 2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(0.1, inplace=True), nn.MaxPool2d(2, 2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(128, 64, 1), nn.BatchNorm2d(64), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.1, inplace=True), nn.MaxPool2d(2, 2),
                nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.LeakyReLU(0.1, inplace=True), nn.MaxPool2d(2, 2),
                nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(512, 256, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(512, 256, 1), nn.BatchNorm2d(256), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.LeakyReLU(0.1, inplace=True), nn.MaxPool2d(2, 2),
                nn.Conv2d(512, 1024, 3, padding=1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(1024, 512, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(512, 1024, 3, padding=1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(1024, 512, 1), nn.BatchNorm2d(512), nn.LeakyReLU(0.1, inplace=True),
                nn.Conv2d(512, 1024, 3, padding=1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.1, inplace=True),
            )
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.classifier = nn.Linear(1024, num_classes)

        def forward(self, x):
            x = self.features(x)
            x = self.avgpool(x)
            return self.classifier(torch.flatten(x, 1))

    constructor = GoogLeNet if name == "GoogLeNet" else DarkNet19
    return constructor(num_classes=num_classes)


class TrainAugment:
    def __call__(self, image):
        from PIL import Image
        method = random.choice((None, Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_180,
                                Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM))
        return image if method is None else image.transpose(method)


def image_transform(augment=False):
    from torchvision import transforms

    return transforms.Compose(
        ([TrainAugment()] if augment else []) + [
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def make_loaders(rows, roots, cfg, seed, cuda):
    import torch

    loaders = {}
    for index, (split, images) in enumerate(rows.items()):
        loaders[split] = torch.utils.data.DataLoader(
            ImageDataset(images, roots, image_transform(split == "train" and
                                                        cfg["augmentation"] == "geometric")),
            batch_size=cfg["batch_size"], shuffle=split == "train", num_workers=cfg["workers"],
            pin_memory=cuda, persistent_workers=cfg["workers"] > 0, worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed + index),
        )
    return loaders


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
    roots = {source: Path(root) for source, root in dataset["roots"].items()}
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


def checked_study(out):
    cfg = json_read(out / "protocol.json")
    if any(not (run_folder(out, cfg, name, seed) / "completed.json").exists()
           for name, seed in planned_runs(cfg)):
        raise ValueError("Finish the prespecified study runs before final testing.")
    dataset, roots, rows = dataset_records(out, verify=True)
    if dataset["manifest_sha256"] != cfg["manifest_sha256"]:
        raise ValueError("The training protocol and test manifest do not match.")
    if cfg["script_sha256"] not in (COMPATIBLE_TRAINING_SCRIPTS | {script_digest()}):
        raise ValueError("Use the same script version for training and final testing.")
    return cfg, roots, rows["test"]


def load_checkpoint(name, folder, device):
    import torch

    weights = torch.load(folder / "final_weights.pt", map_location="cpu", weights_only=True)
    model = build_model(name, len(CLASSES))
    model.load_state_dict(weights)
    del weights
    return model.to(device)


def test(args):
    import torch

    cfg, roots, test_rows = checked_study(args.out)
    device = resolve_device(args.device)
    if cfg["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(cfg["deterministic"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = cfg["deterministic"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.threads:
        torch.set_num_threads(args.threads)
    test_config = {"device": str(device), "torch": str(torch.__version__),
                   "threads": torch.get_num_threads()}
    test_config_path = args.out / "test_protocol.json"
    if test_config_path.exists() and json_read(test_config_path) != test_config:
        raise ValueError("Resume final testing with its original device, PyTorch version and thread settings.")
    json_write(test_config_path, test_config)
    for name, seed in planned_runs(cfg):
        folder = run_folder(args.out, cfg, name, seed)
        if (folder / "test_metrics.json").exists():
            continue
        model = load_checkpoint(name, folder, device)
        loader = make_loaders({"test": test_rows}, roots, cfg, seed, device.type == "cuda")["test"]
        stats, labels, probs = epoch_pass(model, loader, torch.nn.CrossEntropyLoss(), device, collect=True)
        metrics = score_test(folder, test_rows, labels, probs)
        json_write(folder / "test_metrics.json", {**metrics, "test_loss": stats["loss"],
                                                  "test_images": stats["samples"]})
        print(f"Tested {name} seed={seed} | accuracy={metrics['accuracy']:.4f}", flush=True)
        del model, loader
        if device.type == "cuda":
            torch.cuda.empty_cache()


def cam_examples(test_rows, sample_seed):
    examples = []
    for label in CLASSES:
        pool = [row for row in test_rows if row["label"] == label]
        if not pool:
            raise ValueError(f"No test image for Grad-CAM class {label}.")
        # Path-based random ranking is independent of predictions and manifest order.
        examples.append(min(pool, key=lambda row: hashlib.sha256(
            f"{sample_seed}:{row['path']}".encode("utf-8")
        ).digest()))
    return examples


def gradcam_map(model, layer_path, image):
    import torch
    import torch.nn.functional as F

    feature = []
    hook = model.get_submodule(layer_path).register_forward_hook(
        lambda _module, _inputs, output: feature.append(output)
    )
    try:
        with torch.enable_grad():
            logits = model(image.detach().requires_grad_(True))
            if len(feature) != 1 or feature[0].ndim != 4:
                raise RuntimeError(f"Grad-CAM expected one spatial feature map from {layer_path}.")
            prediction = int(logits.argmax(dim=1).item())
            probability = float(logits.detach().softmax(dim=1)[0, prediction].item())
            activation = feature[0]
            gradient, = torch.autograd.grad(logits[0, prediction], activation)
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
            if not torch.isfinite(cam).all() or not math.isfinite(probability):
                raise RuntimeError(f"Non-finite Grad-CAM output from {layer_path}.")
            cam = cam.detach().cpu().numpy()
            spread = float(cam.max() - cam.min())
            normalized = (cam - cam.min()) / spread if spread > 0 else np.zeros_like(cam)
            return normalized, prediction, probability, spread > 0
    finally:
        hook.remove()


def save_gradcam_figure(folder, names, examples, originals, panels, seed):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    plt = plt_module()
    cmap = plt.get_cmap("inferno")
    correct_color, incorrect_color = "#17654e", "#a62f40"
    fig, axes = plt.subplots(len(examples), len(names) + 1,
                             figsize=(max(7.2, 1.36 * (len(names) + 1) + 0.8), 7.35),
                             squeeze=False)
    fig.subplots_adjust(left=0.095, right=0.985, bottom=0.16, top=0.86, wspace=0.11, hspace=0.32)
    fig.text(0.095, 0.965, f"Grad-CAM visualizations of the {len(names)} CNN models",
             fontsize=16, weight="bold", color="#17243a", va="top")
    fig.text(0.095, 0.916, f"Brain tumor classification  |  Training seed {seed}  |  "
             "Same held-out MRI per row", fontsize=10, color="#40516a", va="top")
    for j, name in enumerate(("Input MRI", *names)):
        axes[0, j].set_title(name, fontsize=8, weight="bold", color="#17243a", pad=6)
    for i, (row, original) in enumerate(zip(examples, originals)):
        label = row["label"]
        axes[i, 0].set_ylabel(CLASS_TITLES[label], rotation=0, labelpad=9, va="center",
                              ha="right", fontsize=9, weight="bold", color="#17243a")
        for j, ax in enumerate(axes[i]):
            ax.imshow(original, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color("#9ba7b6")
                spine.set_linewidth(0.7)
            if j == 0:
                continue
            cam, prediction, probability, nonconstant = panels[names[j - 1], i]
            predicted_label = CLASSES[prediction]
            color = correct_color if predicted_label == label else incorrect_color
            ax.imshow(cam, cmap=cmap, vmin=0, vmax=1, alpha=0.66 * cam, interpolation="nearest")
            for spine in ax.spines.values():
                spine.set_color(color)
                spine.set_linewidth(1.1)
            detail = f"{CLASS_TITLES[predicted_label]}  {probability:.0%}"
            if not nonconstant:
                detail += " *"
            ax.set_xlabel(detail, fontsize=8, color=color, labelpad=3)
    fig.legend(handles=[
        Line2D([0], [0], color=correct_color, lw=2, label="Correct prediction"),
        Line2D([0], [0], color=incorrect_color, lw=2, label="Incorrect prediction"),
    ], loc="lower left", bbox_to_anchor=(0.091, 0.066), frameon=False, ncol=2, fontsize=8)
    cax = fig.add_axes((0.73, 0.094, 0.22, 0.012))
    colorbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=cax,
                           orientation="horizontal", ticks=[0, 1])
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label("Relative activation per image", fontsize=8, labelpad=1)
    note = "Maps target the predicted class and are normalized separately for each panel."
    if any(not panel[3] for panel in panels.values()):
        note += "  * No spatial variation in the positive map."
    fig.text(0.095, 0.035, note, fontsize=8, color="#40516a")
    stem = "gradcam_10_cnn_models" if len(names) == 10 else "gradcam_cnn_models"
    fig.savefig(folder / f"{stem}.png", dpi=300, facecolor="white")
    fig.savefig(folder / f"{stem}.pdf", dpi=300, facecolor="white")
    plt.close(fig)


def gradcam(args):
    import torch
    from PIL import Image, ImageOps
    from torchvision.transforms import Resize

    cfg, roots, test_rows = checked_study(args.out)
    if args.seed not in cfg["seeds"]:
        raise ValueError(f"Grad-CAM seed must be one of the trained seeds: {cfg['seeds']}.")
    if any(not (run_folder(args.out, cfg, name, seed) / "test_metrics.json").is_file()
           for name, seed in planned_runs(cfg)):
        raise ValueError("Run the final test before generating Grad-CAM.")
    device = resolve_device(args.device)
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    examples = cam_examples(test_rows, args.sample_seed)
    transform = image_transform()
    resize = Resize((224, 224))
    inputs, originals = [], []
    for row in examples:
        with Image.open(roots[row["source"]] / row["path"]) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            inputs.append(transform(image).unsqueeze(0).to(device))
            originals.append(np.array(resize(image).convert("L")))
    panels, records = {}, []
    names = cfg["models"]
    for name in names:
        folder = run_folder(args.out, cfg, name, args.seed)
        model = load_checkpoint(name, folder, device).eval().requires_grad_(False)
        layer = CAM_LAYERS[name]
        for i, (row, image) in enumerate(zip(examples, inputs)):
            panel = gradcam_map(model, layer, image)
            panels[name, i] = panel
            _, prediction, probability, nonconstant = panel
            records.append({
                "model": name, "seed": args.seed, "test_path": row["path"], "true_class": row["label"],
                "predicted_class": CLASSES[prediction], "probability": probability,
                "correct": CLASSES[prediction] == row["label"], "target_layer": layer,
                "target_class": CLASSES[prediction], "nonconstant_map": nonconstant,
            })
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Grad-CAM: {name}", flush=True)
    out = args.out / "gradcam" / f"seed_{args.seed}_samples_{args.sample_seed}"
    out.mkdir(parents=True, exist_ok=True)
    save_gradcam_figure(out, names, examples, originals, panels, args.seed)
    csv_write(out / "gradcam_predictions.csv", records)
    json_write(out / "gradcam_protocol.json", {
        "manifest_sha256": cfg["manifest_sha256"], "training_seed": args.seed,
        "sample_seed": args.sample_seed, "sample_selection": "One per true class by seeded path hash.",
        "target": "Predicted class logit", "normalization": "Per-image min–max after ReLU and upsampling",
        "target_layers": {name: CAM_LAYERS[name] for name in names},
        "test_paths": {row["label"]: row["path"] for row in examples},
        "device": str(device), "torch": str(torch.__version__),
    })
    print(f"Grad-CAM figure: {out}")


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


def parse_args():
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

    p = sub.add_parser("run", help="Train the models on the fixed split")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--profile", choices=("study", "smoke"), default="study",
                   help="study: full protocol; smoke: VGG16 and AlexNet, limited batches")
    p.add_argument("--models", nargs="+", choices=MODELS)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--carbon-country", default="TUR", type=str.upper,
                   help="ISO alpha-3 country of the electricity grid (default: TUR)")
    p.add_argument("--carbon-interval", type=float, default=5.0,
                   help="CodeCarbon sampling interval in seconds (default: 5)")
    p.add_argument("--order-seed", type=int, default=2026)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0)
    p.add_argument("--augmentation", choices=("none", "geometric"), default="none")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--idle-seconds", type=float, default=30, help="Session baseline when seed idle is disabled")
    p.add_argument("--seed-idle-seconds", type=float, default=0,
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

    args = parser.parse_args()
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


def main():
    args = parse_args()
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


if __name__ == "__main__":
    raise SystemExit(main())
