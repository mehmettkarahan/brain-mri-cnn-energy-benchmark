"""Brain MRI CNN benchmark: dataset."""

from __future__ import annotations

from .common import *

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
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    return import_module(f"study.{name}.model").build_model(num_classes)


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
