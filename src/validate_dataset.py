from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Iterable


def find_stems(folder: Path, exts: set[str]) -> dict[str, Path]:
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]
    return {p.stem: p for p in files}


def parse_label_file(
    label_path: Path,
    class_count: int,
    coord_tolerance: float,
) -> tuple[list[str], list[str], Counter]:
    errors: list[str] = []
    warnings: list[str] = []
    class_counter: Counter = Counter()

    raw = label_path.read_text(encoding="utf-8").strip()
    if not raw:
        warnings.append(f"empty label file: {label_path}")
        return errors, warnings, class_counter

    for line_idx, line in enumerate(raw.splitlines(), start=1):
        parts = line.strip().split()
        if len(parts) != 5:
            errors.append(f"{label_path}:{line_idx} expected 5 columns, found {len(parts)}")
            continue

        try:
            cls = int(float(parts[0]))
            x, y, w, h = [float(v) for v in parts[1:]]
        except ValueError:
            errors.append(f"{label_path}:{line_idx} has non-numeric value")
            continue

        if cls < 0 or cls >= class_count:
            errors.append(f"{label_path}:{line_idx} class {cls} out of range [0, {class_count - 1}]")

        for name, value in zip(("x", "y", "w", "h"), (x, y, w, h)):
            if value < 0.0 or value > 1.0:
                # Minor overflow often comes from annotation rounding; keep as warning within tolerance.
                if (-coord_tolerance) <= value <= (1.0 + coord_tolerance):
                    warnings.append(
                        f"{label_path}:{line_idx} {name}={value} slightly outside [0,1] within tolerance"
                    )
                else:
                    errors.append(f"{label_path}:{line_idx} {name}={value} outside [0,1]")

        if (x - w / 2) < 0 or (y - h / 2) < 0 or (x + w / 2) > 1 or (y + h / 2) > 1:
            warnings.append(f"{label_path}:{line_idx} bbox extends outside image bounds")

        class_counter[cls] += 1

    return errors, warnings, class_counter


def run_checks(data_root: Path, class_names: Iterable[str], coord_tolerance: float) -> dict:
    class_names = list(class_names)
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    label_exts = {".txt"}

    splits = {
        "train": {
            "images": data_root / "train" / "train" / "images",
            "labels": data_root / "train" / "train" / "labels",
        },
        "val": {
            "images": data_root / "val" / "val" / "images",
            "labels": data_root / "val" / "val" / "labels",
        },
        "test": {
            "images": data_root / "test" / "test" / "images",
            "labels": data_root / "test" / "test" / "labels",
        },
    }

    report: dict = {
        "class_names": class_names,
        "splits": {},
        "errors": [],
        "warnings": [],
        "class_distribution": {name: 0 for name in class_names},
    }

    for split_name, paths in splits.items():
        img_dir = paths["images"]
        lbl_dir = paths["labels"]

        if not img_dir.exists() or not lbl_dir.exists():
            report["errors"].append(f"missing split folders for {split_name}: {img_dir} | {lbl_dir}")
            continue

        image_stems = find_stems(img_dir, image_exts)
        label_stems = find_stems(lbl_dir, label_exts)

        missing_labels = sorted(set(image_stems) - set(label_stems))
        missing_images = sorted(set(label_stems) - set(image_stems))

        split_counter: Counter = Counter()
        split_errors: list[str] = []
        split_warnings: list[str] = []

        for stem in sorted(set(image_stems) & set(label_stems)):
            label_path = label_stems[stem]
            errors, warnings, cls_counter = parse_label_file(
                label_path,
                class_count=len(class_names),
                coord_tolerance=coord_tolerance,
            )
            split_errors.extend(errors)
            split_warnings.extend(warnings)
            split_counter.update(cls_counter)

        report["splits"][split_name] = {
            "images": len(image_stems),
            "labels": len(label_stems),
            "matched_pairs": len(set(image_stems) & set(label_stems)),
            "missing_labels": missing_labels,
            "missing_images": missing_images,
            "class_distribution": {class_names[k]: int(v) for k, v in split_counter.items()},
            "errors": split_errors,
            "warnings": split_warnings,
        }

        report["errors"].extend([f"[{split_name}] {x}" for x in split_errors])
        report["warnings"].extend([f"[{split_name}] {x}" for x in split_warnings])

        if missing_labels:
            report["errors"].append(f"[{split_name}] missing labels for {len(missing_labels)} images")
        if missing_images:
            report["errors"].append(f"[{split_name}] missing images for {len(missing_images)} labels")

        for cls_idx, count in split_counter.items():
            report["class_distribution"][class_names[cls_idx]] += int(count)

    report["passed"] = len(report["errors"]) == 0
    return report


def write_dataset_yaml(dataset_yaml_path: Path) -> None:
    content = (
        "path: Data\n"
        "train: train/train/images\n"
        "val: val/val/images\n"
        "test: test/test/images\n"
        "names:\n"
        "  0: abiotic\n"
        "  1: insect\n"
        "  2: disease\n"
    )
    dataset_yaml_path.parent.mkdir(parents=True, exist_ok=True)
    dataset_yaml_path.write_text(content, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate YOLO dataset integrity and annotation quality.")
    parser.add_argument("--data-root", default="Data", help="Dataset root containing train/ val/ test subfolders")
    parser.add_argument("--report", default="artifacts/data_sanity_report.json", help="Output JSON report path")
    parser.add_argument("--dataset-yaml", default="configs/dataset.yaml", help="Path to write dataset yaml")
    parser.add_argument(
        "--class-names",
        nargs=3,
        default=["abiotic", "insect", "disease"],
        help="Ordered class names for ids 0..N-1",
    )
    parser.add_argument(
        "--coord-tolerance",
        type=float,
        default=0.05,
        help="Allowed overflow tolerance for normalized coordinates before marking as hard error",
    )
    args = parser.parse_args()

    data_root = Path(args.data_root)
    report_path = Path(args.report)
    dataset_yaml_path = Path(args.dataset_yaml)

    report = run_checks(
        data_root=data_root,
        class_names=args.class_names,
        coord_tolerance=args.coord_tolerance,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_dataset_yaml(dataset_yaml_path)

    print(f"Wrote report: {report_path}")
    print(f"Wrote dataset yaml: {dataset_yaml_path}")
    print(f"Passed: {report['passed']}")
    print(f"Errors: {len(report['errors'])} | Warnings: {len(report['warnings'])}")

    if not report["passed"]:
        for err in report["errors"][:20]:
            print(f"ERROR: {err}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
