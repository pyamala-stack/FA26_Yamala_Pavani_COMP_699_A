
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from src.config import (
    SPLIT_ROOT,
    SPLIT_NAMES,
    CLASS_NAMES,
    IMAGE_EXTENSIONS,
)

IMAGE_EXTENSIONS = {ext.lower() for ext in IMAGE_EXTENSIONS}


def calculate_sha256(file_path):
    """Calculate the SHA-256 hash of a file."""
    sha256 = hashlib.sha256()

    with file_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def inspect_image(file_path):
    """Check image readability and return image metadata."""
    try:
        with Image.open(file_path) as image:
            image.verify()

        with Image.open(file_path) as image:
            width, height = image.size
            image_format = image.format

            if width <= 0 or height <= 0:
                raise ValueError("Invalid image dimensions.")

        return {
            "valid": True,
            "width": width,
            "height": height,
            "format": image_format,
            "error": None,
        }

    except (OSError, ValueError, UnidentifiedImageError) as error:
        return {
            "valid": False,
            "width": None,
            "height": None,
            "format": None,
            "error": str(error),
        }


def audit_dataset(data_root=SPLIT_ROOT):
    """Audit dataset files, image quality, class counts and duplicates."""
    root = Path(data_root).resolve()

    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {root}"
        )

    report = {
        "data_root": str(root),
        "class_names": CLASS_NAMES,
        "splits": {},
        "total_files": 0,
        "total_images": 0,
        "total_valid_images": 0,
        "total_unreadable_images": 0,
        "total_unsupported_files": 0,
        "exact_duplicate_hashes_within_splits": [],
        "exact_duplicate_hashes_across_splits": [],
        "warnings": [],
    }

    hash_locations = defaultdict(list)
    split_totals = Counter()

    for split in SPLIT_NAMES:
        split_dir = root / split

        report["splits"][split] = {
            "classes": {},
            "total_files": 0,
            "total_images": 0,
            "total_valid_images": 0,
            "total_unreadable_images": 0,
            "total_unsupported_files": 0,
            "missing_class_directories": [],
        }

        if not split_dir.is_dir():
            report["warnings"].append(
                f"Missing split directory: {split_dir}"
            )
            report["splits"][split]["missing_split_directory"] = True
            continue

        report["splits"][split]["missing_split_directory"] = False

        for class_name in CLASS_NAMES:
            class_dir = split_dir / class_name

            if not class_dir.is_dir():
                report["splits"][split][
                    "missing_class_directories"
                ].append(class_name)

                report["splits"][split]["classes"][class_name] = {
                    "image_count": 0,
                    "valid_image_count": 0,
                    "unreadable_count": 0,
                    "unsupported_file_count": 0,
                    "dimensions": {},
                    "formats": {},
                    "unreadable_examples": [],
                }
                continue

            all_files = sorted(
                path
                for path in class_dir.rglob("*")
                if path.is_file()
            )

            image_files = [
                path for path in all_files
                if path.suffix.lower() in IMAGE_EXTENSIONS
            ]

            unsupported_files = [
                path for path in all_files
                if path.suffix.lower() not in IMAGE_EXTENSIONS
            ]

            dimensions = Counter()
            formats = Counter()
            unreadable_examples = []

            valid_count = 0
            unreadable_count = 0

            for file_path in image_files:
                metadata = inspect_image(file_path)

                if not metadata["valid"]:
                    unreadable_count += 1

                    if len(unreadable_examples) < 10:
                        unreadable_examples.append({
                            "file": str(file_path),
                            "error": metadata["error"],
                        })

                    continue

                valid_count += 1

                dimensions[
                    f"{metadata['width']}x{metadata['height']}"
                ] += 1

                if metadata["format"]:
                    formats[metadata["format"]] += 1

                file_hash = calculate_sha256(file_path)

                hash_locations[file_hash].append({
                    "split": split,
                    "class": class_name,
                    "path": str(file_path),
                })

            class_report = {
                "image_count": len(image_files),
                "valid_image_count": valid_count,
                "unreadable_count": unreadable_count,
                "unsupported_file_count": len(unsupported_files),
                "dimensions": dict(dimensions.most_common()),
                "formats": dict(formats.most_common()),
                "unreadable_examples": unreadable_examples,
                "unsupported_examples": [
                    str(path) for path in unsupported_files[:10]
                ],
            }

            report["splits"][split]["classes"][class_name] = class_report

            split_totals["files"] += len(all_files)
            split_totals["images"] += len(image_files)
            split_totals["valid"] += valid_count
            split_totals["unreadable"] += unreadable_count
            split_totals["unsupported"] += len(unsupported_files)

            report["splits"][split]["total_files"] += len(all_files)
            report["splits"][split]["total_images"] += len(image_files)
            report["splits"][split]["total_valid_images"] += valid_count
            report["splits"][split]["total_unreadable_images"] += unreadable_count
            report["splits"][split]["total_unsupported_files"] += len(unsupported_files)

        missing_classes = report["splits"][split]["missing_class_directories"]

        if missing_classes:
            report["warnings"].append(
                f"Missing class directories in {split}: {missing_classes}"
            )

    report["total_files"] = split_totals["files"]
    report["total_images"] = split_totals["images"]
    report["total_valid_images"] = split_totals["valid"]
    report["total_unreadable_images"] = split_totals["unreadable"]
    report["total_unsupported_files"] = split_totals["unsupported"]

    # Identify exact duplicate images within and across splits.
    for file_hash, locations in hash_locations.items():
        if len(locations) < 2:
            continue

        splits_found = sorted({
            location["split"] for location in locations
        })

        duplicate_record = {
            "sha256": file_hash,
            "occurrences": len(locations),
            "splits": splits_found,
            "files": locations,
        }

        if len(splits_found) > 1:
            report["exact_duplicate_hashes_across_splits"].append(
                duplicate_record
            )
        else:
            report["exact_duplicate_hashes_within_splits"].append(
                duplicate_record
            )

    if report["total_unreadable_images"] > 0:
        report["warnings"].append(
            "Unreadable images were detected. Review the reported files."
        )

    if report["total_unsupported_files"] > 0:
        report["warnings"].append(
            "Unsupported files were detected inside class directories."
        )

    if report["exact_duplicate_hashes_within_splits"]:
        report["warnings"].append(
            "Exact duplicate images were detected within a dataset split."
        )

    if report["exact_duplicate_hashes_across_splits"]:
        report["warnings"].append(
            "Exact duplicate images occur across splits. "
            "Investigate possible data leakage before training."
        )

    report["warnings"].append(
        "This audit checks exact file-content duplicates. "
        "It cannot establish patient-level separation or detect "
        "all visually similar images."
    )

    return report


def save_audit_report(report, output_path):
    """Save the audit report as JSON."""
    output_path = Path(output_path)

    if not output_path.is_absolute():
        output_path = Path.cwd() / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4, ensure_ascii=False)

    return output_path.resolve()


def main():
    parser = argparse.ArgumentParser(
        description="Audit the chest X-ray dataset."
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=SPLIT_ROOT,
        help="Dataset root containing train, val and test folders.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/data_audit.json"),
        help="Path for the JSON audit report.",
    )

    args = parser.parse_args()

    report = audit_dataset(args.data_root)

    output_path = save_audit_report(
        report,
        args.output,
    )

    print("\nDATASET AUDIT SUMMARY")
    print("=" * 55)
    print(f"Dataset root: {report['data_root']}")
    print(f"Total files: {report['total_files']}")
    print(f"Total images: {report['total_images']}")
    print(f"Valid images: {report['total_valid_images']}")
    print(f"Unreadable images: {report['total_unreadable_images']}")
    print(f"Unsupported files: {report['total_unsupported_files']}")

    for split, details in report["splits"].items():
        print(f"\n{split.upper()}")

        for class_name, class_details in details["classes"].items():
            print(
                f"{class_name}: "
                f"{class_details['image_count']} images, "
                f"{class_details['valid_image_count']} valid, "
                f"{class_details['unreadable_count']} unreadable"
            )

    print("\nExact duplicate hashes across splits:",
          len(report["exact_duplicate_hashes_across_splits"]))

    print("Exact duplicate hashes within splits:",
          len(report["exact_duplicate_hashes_within_splits"]))

    print("\nWarnings:")
    for warning in report["warnings"]:
        print(f"- {warning}")

    print(f"\nAudit report saved to: {output_path}")


if __name__ == "__main__":
    main()
