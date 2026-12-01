
"""Create reproducible, duplicate-free train, validation, and test splits."""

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


DEFAULT_DESTINATION = Path("data/lung_xray_split_generated")
SPLIT_RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}


def calculate_hash(image_path):
    """Return the SHA-256 hash of an image."""

    sha256 = hashlib.sha256()

    with image_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def validate_image(image_path):
    """Check whether an image can be opened and verified."""

    try:
        with Image.open(image_path) as image:
            image.verify()
        return True

    except (OSError, UnidentifiedImageError):
        return False


def scan_source(source):
    """Scan source images and remove exact duplicate content."""

    unique_images = {}
    duplicate_records = []
    class_counts = defaultdict(int)

    for class_name in CLASS_NAMES:
        class_folder = source / class_name

        if not class_folder.is_dir():
            raise FileNotFoundError(
                f"Missing class folder: {class_folder.resolve()}"
            )

        images = sorted(
            path
            for path in class_folder.rglob("*")
            if path.is_file()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        if not images:
            raise RuntimeError(
                f"No supported images found in: {class_folder}"
            )

        for image_path in images:
            if not validate_image(image_path):
                raise RuntimeError(
                    f"Unreadable image found: {image_path.resolve()}"
                )

            image_hash = calculate_hash(image_path)

            if image_hash in unique_images:
                original = unique_images[image_hash]

                if original["class_name"] != class_name:
                    raise ValueError(
                        "Identical image content found in different "
                        f"classes: {original['class_name']} and "
                        f"{class_name}. Resolve the conflicting labels "
                        "before splitting."
                    )

                duplicate_records.append({
                    "duplicate_path": str(image_path.resolve()),
                    "original_path": str(
                        original["source_path"].resolve()
                    ),
                    "sha256": image_hash,
                    "class_name": class_name,
                })
                continue

            unique_images[image_hash] = {
                "class_name": class_name,
                "source_path": image_path,
                "sha256": image_hash,
            }

            class_counts[class_name] += 1

    for class_name in CLASS_NAMES:
        if class_counts[class_name] < 10:
            raise RuntimeError(
                f"Only {class_counts[class_name]} unique images "
                f"found for {class_name}. At least 10 are required."
            )

    return unique_images, duplicate_records, dict(class_counts)


def create_class_splits(unique_images, seed):
    """Create reproducible class-stratified splits."""

    class_images = {
        class_name: []
        for class_name in CLASS_NAMES
    }

    for record in unique_images.values():
        class_images[record["class_name"]].append(record)

    split_records = {
        split: []
        for split in SPLIT_RATIOS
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


def validate_destination(source, destination):
    """Protect source data and existing destination contents."""

    source = source.resolve()
    destination = destination.resolve()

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
                f"Destination exists and is not a directory: {destination}"
            )

        if any(destination.iterdir()):
            raise FileExistsError(
                f"Destination is not empty: {destination}\n"
                "Choose a new destination folder."
            )

    return source, destination


def verify_split_overlap(split_records):
    """Verify that source paths and image hashes do not overlap."""

    seen_hashes = {}
    seen_paths = {}

    for split_name, records in split_records.items():
        for record in records:
            image_hash = record["sha256"]
            source_path = str(record["source_path"].resolve())

            if image_hash in seen_hashes:
                raise RuntimeError(
                    f"Image hash overlap between {seen_hashes[image_hash]} "
                    f"and {split_name}."
                )

            if source_path in seen_paths:
                raise RuntimeError(
                    f"Source path overlap between {seen_paths[source_path]} "
                    f"and {split_name}."
                )

            seen_hashes[image_hash] = split_name
            seen_paths[source_path] = split_name


def copy_splits(split_records, destination):
    """Copy images and build the split manifest."""

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "splits": {},
    }

    split_counts = {}

    for split_name, records in split_records.items():
        manifest["splits"][split_name] = []
        split_counts[split_name] = defaultdict(int)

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

            copied_hash = calculate_hash(target_path)

            if copied_hash != record["sha256"]:
                raise RuntimeError(
                    f"Copied image hash mismatch: {target_path}"
                )

            manifest["splits"][split_name].append({
                "source_path": str(source_path.resolve()),
                "output_path": str(target_path.resolve()),
                "class_name": class_name,
                "label": CLASS_NAMES.index(class_name),
                "sha256": record["sha256"],
            })

            split_counts[split_name][class_name] += 1

    return manifest, split_counts


def save_manifest(manifest, destination, seed, class_counts):
    """Save the split manifest and experiment settings."""

    manifest["settings"] = {
        "random_seed": seed,
        "split_ratios": SPLIT_RATIOS,
        "class_names": CLASS_NAMES,
        "source_class_counts": class_counts,
        "duplicate_policy": (
            "Exact duplicates within a class are retained only once. "
            "Identical content across different classes is rejected."
        ),
        "patient_level_separation_verified": False,
    }

    manifest_path = destination / "split_manifest.json"

    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    return manifest_path


def print_summary(
    source,
    destination,
    duplicate_records,
    unique_images,
    split_counts,
):
    print("\nDataset splitting completed successfully.")
    print(f"Source: {source}")
    print(f"Destination: {destination}")
    print(f"Duplicate images removed: {len(duplicate_records)}")
    print(f"Unique images retained: {len(unique_images)}")

    print("\nSplit summary:")

    for split_name in SPLIT_RATIOS:
        total = 0

        for class_name in CLASS_NAMES:
            count = split_counts[split_name][class_name]
            total += count

            print(
                f"{split_name:5s} | {class_name:16s} | {count}"
            )

        print(f"{split_name:5s} TOTAL: {total}")

    print("\nSplit manifest: split_manifest.json")


def prepare_splits(source, destination, seed=SEED):
    """Run the complete safe dataset-splitting process."""

    source = Path(source)
    destination = Path(destination)

    if not isinstance(seed, int) or seed < 0:
        raise ValueError("Seed must be a non-negative integer.")

    if not source.is_dir():
        raise FileNotFoundError(
            f"Source directory not found: {source.resolve()}"
        )

    source, destination = validate_destination(source, destination)

    unique_images, duplicate_records, class_counts = scan_source(source)

    split_records = create_class_splits(unique_images, seed)

    verify_split_overlap(split_records)

    destination.mkdir(parents=True, exist_ok=True)

    try:
        manifest, split_counts = copy_splits(
            split_records,
            destination,
        )

        manifest_path = save_manifest(
            manifest,
            destination,
            seed,
            class_counts,
        )

    except Exception:
        shutil.rmtree(destination)
        raise

    print_summary(
        source,
        destination,
        duplicate_records,
        unique_images,
        split_counts,
    )

    return manifest_path


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create reproducible, duplicate-free "
            "train, validation, and test splits."
        )
    )

    parser.add_argument(
        "--source",
        required=True,
        help="Source folder containing the three class directories.",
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

    prepare_splits(
        source=args.source,
        destination=args.destination,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
