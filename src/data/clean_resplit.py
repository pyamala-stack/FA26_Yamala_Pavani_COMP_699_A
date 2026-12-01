
"""Remove exact duplicates and create reproducible splits from an existing dataset."""

import argparse
import hashlib
import json
import random
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.config import CLASS_NAMES, IMAGE_EXTENSIONS, SEED


DEFAULT_SOURCE = Path("data/lung_xray_split")
DEFAULT_DESTINATION = Path("data/lung_xray_split_clean_generated")

SPLIT_NAMES = ("train", "val", "test")

SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}


def file_hash(path):
    """Calculate the SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def validate_image(path):
    """Check whether an image can be opened and verified."""

    try:
        with Image.open(path) as image:
            image.verify()
        return True

    except (OSError, UnidentifiedImageError):
        return False


def validate_paths(source, destination):
    """Validate source and protect existing destination contents."""

    source = Path(source).resolve()
    destination = Path(destination).resolve()

    if not source.is_dir():
        raise FileNotFoundError(
            f"Source directory not found: {source}"
        )

    if source == destination:
        raise ValueError(
            "Source and destination cannot be the same directory."
        )

    if source in destination.parents:
        raise ValueError(
            "Destination cannot be inside the source directory."
        )

    if destination in source.parents:
        raise ValueError(
            "Destination cannot contain the source directory."
        )

    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(
                f"Destination is not a directory: {destination}"
            )

        if any(destination.iterdir()):
            raise FileExistsError(
                f"Destination is not empty: {destination}\n"
                "Choose a new destination folder."
            )

    return source, destination


def collect_unique_images(source):
    """Collect images from all existing splits and remove exact duplicates."""

    unique_images = {}
    duplicate_records = []
    class_counts = defaultdict(int)

    for split_name in SPLIT_NAMES:
        for class_name in CLASS_NAMES:
            folder = source / split_name / class_name

            if not folder.is_dir():
                raise FileNotFoundError(
                    f"Missing class folder: {folder}"
                )

            images = sorted(
                path
                for path in folder.rglob("*")
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )

            if not images:
                raise RuntimeError(
                    f"No supported images found in: {folder}"
                )

            for image_path in images:
                if not validate_image(image_path):
                    raise RuntimeError(
                        f"Unreadable image found: {image_path}"
                    )

                digest = file_hash(image_path)

                if digest in unique_images:
                    original = unique_images[digest]

                    if original["class_name"] != class_name:
                        raise ValueError(
                            "Identical image content found in "
                            f"different classes: "
                            f"{original['class_name']} and {class_name}. "
                            "Resolve the conflicting labels first."
                        )

                    duplicate_records.append({
                        "duplicate_path": str(image_path.resolve()),
                        "original_path": str(
                            original["source_path"].resolve()
                        ),
                        "sha256": digest,
                        "class_name": class_name,
                    })
                    continue

                unique_images[digest] = {
                    "source_path": image_path,
                    "class_name": class_name,
                    "sha256": digest,
                    "original_split": split_name,
                }

                class_counts[class_name] += 1

    for class_name in CLASS_NAMES:
        if class_counts[class_name] < 10:
            raise RuntimeError(
                f"Only {class_counts[class_name]} unique images "
                f"found for {class_name}. At least 10 are required."
            )

    return unique_images, duplicate_records, dict(class_counts)


def create_splits(unique_images, seed):
    """Create deterministic, class-stratified splits."""

    class_images = {
        class_name: []
        for class_name in CLASS_NAMES
    }

    for record in unique_images.values():
        class_images[record["class_name"]].append(record)

    split_records = {
        split_name: []
        for split_name in SPLIT_NAMES
    }

    for class_index, class_name in enumerate(CLASS_NAMES):
        images = class_images[class_name]

        rng = random.Random(seed + class_index)
        rng.shuffle(images)

        total = len(images)
        train_count = int(total * SPLIT_RATIOS["train"])
        val_count = int(total * SPLIT_RATIOS["val"])

        groups = {
            "train": images[:train_count],
            "val": images[train_count:train_count + val_count],
            "test": images[train_count + val_count:],
        }

        for split_name, records in groups.items():
            split_records[split_name].extend(records)

    return split_records


def verify_no_overlap(split_records):
    """Check that no image hash or source path appears in multiple splits."""

    seen_hashes = {}
    seen_paths = {}

    for split_name, records in split_records.items():
        for record in records:
            digest = record["sha256"]
            source_path = str(record["source_path"].resolve())

            if digest in seen_hashes:
                raise RuntimeError(
                    f"Duplicate image hash across splits: "
                    f"{seen_hashes[digest]} and {split_name}"
                )

            if source_path in seen_paths:
                raise RuntimeError(
                    f"Source path appears in multiple splits: "
                    f"{source_path}"
                )

            seen_hashes[digest] = split_name
            seen_paths[source_path] = split_name


def copy_splits(split_records, destination):
    """Copy split images and create manifest records."""

    manifest_splits = {
        split_name: []
        for split_name in SPLIT_NAMES
    }

    split_counts = {
        split_name: defaultdict(int)
        for split_name in SPLIT_NAMES
    }

    for split_name, records in split_records.items():
        class_indices = defaultdict(int)

        for record in records:
            class_name = record["class_name"]
            source_path = record["source_path"]

            target_dir = destination / split_name / class_name
            target_dir.mkdir(parents=True, exist_ok=True)

            index = class_indices[class_name]
            class_indices[class_name] += 1

            output_name = f"{index:06d}_{source_path.name}"
            target_path = target_dir / output_name

            shutil.copy2(source_path, target_path)

            copied_hash = file_hash(target_path)

            if copied_hash != record["sha256"]:
                raise RuntimeError(
                    f"Copied image hash mismatch: {target_path}"
                )

            manifest_splits[split_name].append({
                "source_path": str(source_path.resolve()),
                "output_path": str(target_path.resolve()),
                "class_name": class_name,
                "label": CLASS_NAMES.index(class_name),
                "original_split": record["original_split"],
                "sha256": record["sha256"],
            })

            split_counts[split_name][class_name] += 1

    return manifest_splits, split_counts


def save_manifest(
    destination,
    manifest_splits,
    seed,
    class_counts,
    duplicate_records,
):
    """Save the split manifest and processing settings."""

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "settings": {
            "random_seed": seed,
            "split_ratios": SPLIT_RATIOS,
            "class_names": CLASS_NAMES,
            "source_class_counts": class_counts,
            "duplicate_count_removed": len(duplicate_records),
            "patient_level_separation_verified": False,
        },
        "duplicates_removed": duplicate_records,
        "splits": manifest_splits,
    }

    manifest_path = destination / "split_manifest.json"

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    return manifest_path


def print_summary(
    source,
    destination,
    unique_images,
    duplicate_records,
    split_counts,
    manifest_path,
):
    """Print the dataset cleaning and splitting summary."""

    print("\nClean dataset created successfully.")
    print(f"Source: {source}")
    print(f"Destination: {destination}")
    print(f"Exact duplicate files removed: {len(duplicate_records)}")
    print(f"Unique images retained: {len(unique_images)}")

    print("\nSplit summary:")

    for split_name in SPLIT_NAMES:
        total = 0

        for class_name in CLASS_NAMES:
            count = split_counts[split_name][class_name]
            total += count

            print(
                f"{split_name:5s} | {class_name:16s} | {count}"
            )

        print(f"{split_name:5s} TOTAL: {total}")

    print(f"\nSplit manifest: {manifest_path}")


def clean_resplit(source, destination, seed=SEED):
    """Clean an existing split dataset and create new reproducible splits."""

    if not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")

    source, destination = validate_paths(source, destination)

    unique_images, duplicate_records, class_counts = (
        collect_unique_images(source)
    )

    split_records = create_splits(unique_images, seed)

    verify_no_overlap(split_records)

    destination.mkdir(parents=True, exist_ok=True)

    try:
        manifest_splits, split_counts = copy_splits(
            split_records,
            destination,
        )

        manifest_path = save_manifest(
            destination,
            manifest_splits,
            seed,
            class_counts,
            duplicate_records,
        )

    except Exception:
        shutil.rmtree(destination)
        raise

    print_summary(
        source,
        destination,
        unique_images,
        duplicate_records,
        split_counts,
        manifest_path,
    )

    return manifest_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Remove exact duplicates from an existing split dataset "
            "and create new reproducible train, validation, and test splits."
        )
    )

    parser.add_argument(
        "--source",
        default=str(DEFAULT_SOURCE),
        help="Existing dataset containing train, val, and test folders.",
    )

    parser.add_argument(
        "--destination",
        default=str(DEFAULT_DESTINATION),
        help="New output folder. Existing non-empty folders are protected.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed for reproducible splitting.",
    )

    args = parser.parse_args()

    clean_resplit(
        source=args.source,
        destination=args.destination,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
