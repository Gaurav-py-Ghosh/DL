from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from ultralytics import YOLO

from model_bifpn_cbam import register_custom_modules


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter

    return 0.0 if union <= 0 else inter / union


def xywhn_to_xyxy(box: np.ndarray, width: int, height: int) -> np.ndarray:
    x, y, w, h = box
    x1 = (x - w / 2.0) * width
    y1 = (y - h / 2.0) * height
    x2 = (x + w / 2.0) * width
    y2 = (y + h / 2.0) * height
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def load_ground_truth_boxes(label_path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    if not label_path.exists() or label_path.stat().st_size == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.int32)

    boxes = []
    classes = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        cls = int(float(parts[0]))
        vals = np.array([float(v) for v in parts[1:]], dtype=np.float32)
        boxes.append(xywhn_to_xyxy(vals, width=width, height=height))
        classes.append(cls)

    if not boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.int32)

    return np.stack(boxes), np.array(classes, dtype=np.int32)


def match_for_class(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    iou_threshold: float,
) -> tuple[int, int, int, list[float]]:
    if len(pred_boxes) == 0 and len(gt_boxes) == 0:
        return 0, 0, 0, []
    if len(pred_boxes) == 0:
        return 0, 0, len(gt_boxes), []
    if len(gt_boxes) == 0:
        return 0, len(pred_boxes), 0, []

    order = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[order]

    matched_gt: set[int] = set()
    tp = 0
    fp = 0
    matched_ious: list[float] = []

    for pbox in pred_boxes:
        best_iou = 0.0
        best_gt = -1
        for gt_idx, gbox in enumerate(gt_boxes):
            if gt_idx in matched_gt:
                continue
            iou = box_iou_xyxy(pbox, gbox)
            if iou > best_iou:
                best_iou = iou
                best_gt = gt_idx

        if best_iou >= iou_threshold and best_gt >= 0:
            tp += 1
            matched_gt.add(best_gt)
            matched_ious.append(best_iou)
        else:
            fp += 1

    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn, matched_ious


def resolve_test_images_path(data_yaml: Path, split: str = "test") -> Path:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path", "."))
    split_rel = Path(cfg[split])

    root_candidates: list[Path] = []
    if root.is_absolute():
        root_candidates.append(root)
    else:
        root_candidates.extend(
            [
                (data_yaml.parent / root).resolve(),
                (data_yaml.parent.parent / root).resolve(),
                (Path.cwd() / root).resolve(),
            ]
        )

    seen: set[str] = set()
    unique_roots: list[Path] = []
    for candidate in root_candidates:
        key = str(candidate).lower()
        if key not in seen:
            seen.add(key)
            unique_roots.append(candidate)

    for base_root in unique_roots:
        split_path = split_rel if split_rel.is_absolute() else (base_root / split_rel)
        if split_path.exists():
            return split_path.resolve()

    # Fallback for datasets that define split paths directly relative to project root.
    fallback_candidates = [
        (data_yaml.parent / split_rel).resolve(),
        (data_yaml.parent.parent / split_rel).resolve(),
        (Path.cwd() / split_rel).resolve(),
    ]
    for fallback in fallback_candidates:
        if fallback.exists():
            return fallback.resolve()

    tried = [str(p) for p in unique_roots + fallback_candidates]
    raise FileNotFoundError(f"Could not resolve '{split}' images path. Tried: {tried}")


def evaluate_custom_metrics(
    model: YOLO,
    test_images_dir: Path,
    class_ids: list[int],
    conf: float,
    iou: float,
) -> dict[str, Any]:
    counts = {cid: {"tp": 0, "fp": 0, "fn": 0} for cid in class_ids}
    all_ious: list[float] = []
    latency_ms: list[float] = []

    for result in model.predict(source=str(test_images_dir), conf=conf, iou=iou, stream=True, verbose=False):
        image_path = Path(result.path)
        h, w = result.orig_shape
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"

        gt_boxes, gt_cls = load_ground_truth_boxes(label_path, width=w, height=h)

        if result.boxes is not None and len(result.boxes) > 0:
            pred_boxes = result.boxes.xyxy.cpu().numpy()
            pred_cls = result.boxes.cls.cpu().numpy().astype(np.int32)
            pred_scores = result.boxes.conf.cpu().numpy()
        else:
            pred_boxes = np.empty((0, 4), dtype=np.float32)
            pred_cls = np.empty((0,), dtype=np.int32)
            pred_scores = np.empty((0,), dtype=np.float32)

        if hasattr(result, "speed") and isinstance(result.speed, dict) and "inference" in result.speed:
            latency_ms.append(float(result.speed["inference"]))

        for cid in class_ids:
            gt_mask = gt_cls == cid
            pred_mask = pred_cls == cid

            tp, fp, fn, ious = match_for_class(
                gt_boxes=gt_boxes[gt_mask],
                pred_boxes=pred_boxes[pred_mask],
                pred_scores=pred_scores[pred_mask],
                iou_threshold=iou,
            )
            counts[cid]["tp"] += tp
            counts[cid]["fp"] += fp
            counts[cid]["fn"] += fn
            all_ious.extend(ious)

    f1_per_class = {}
    for cid in class_ids:
        tp = counts[cid]["tp"]
        fp = counts[cid]["fp"]
        fn = counts[cid]["fn"]

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        f1_per_class[cid] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "tp": tp,
            "fp": fp,
            "fn": fn,
        }

    return {
        "mean_iou": float(np.mean(all_ious)) if all_ious else 0.0,
        "f1_per_class": f1_per_class,
        "latency_ms": float(np.mean(latency_ms)) if latency_ms else 0.0,
    }


def copy_pr_curve(val_dir: Path, dst_dir: Path, model_name: str) -> str:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for filename in (
        "BoxPR_curve.png",
        "PR_curve.png",
        "PR_curve_box.png",
    ):
        src = val_dir / filename
        if src.exists():
            dst = dst_dir / f"{model_name}_{filename}"
            shutil.copy2(src, dst)
            return str(dst)
    return ""


def evaluate_model(
    model_name: str,
    weight_path: Path,
    data_yaml: Path,
    output_root: Path,
    conf: float,
    iou: float,
    imgsz: int,
    batch: int,
) -> dict[str, Any]:
    register_custom_modules()
    model = YOLO(str(weight_path))

    val_out_dir = output_root / "val"
    val_metrics = model.val(
        data=str(data_yaml),
        split="test",
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        batch=batch,
        plots=True,
        project=str(val_out_dir),
        name=model_name,
        exist_ok=True,
        verbose=False,
    )

    box = val_metrics.box
    map50 = float(getattr(box, "map50", 0.0))
    map5095 = float(getattr(box, "map", 0.0))
    mar = float(getattr(box, "mr", 0.0))

    test_images_dir = resolve_test_images_path(data_yaml, split="test")
    class_ids = list(range(len(val_metrics.names)))
    custom = evaluate_custom_metrics(
        model=model,
        test_images_dir=test_images_dir,
        class_ids=class_ids,
        conf=conf,
        iou=iou,
    )

    pr_curve_path = copy_pr_curve(Path(val_metrics.save_dir), output_root / "pr_curves", model_name)

    params_m = sum(p.numel() for p in model.model.parameters()) / 1e6
    size_mb = weight_path.stat().st_size / (1024 * 1024)

    out = {
        "model": model_name,
        "weights": str(weight_path),
        "mAP50": map50,
        "mAP50_95": map5095,
        "mAR": mar,
        "mIoU": custom["mean_iou"],
        "latency_ms": custom["latency_ms"],
        "params_m": params_m,
        "size_mb": size_mb,
        "pr_curve_figure": pr_curve_path,
        "f1_per_class": custom["f1_per_class"],
    }
    return out


def write_summary_csv(rows: list[dict[str, Any]], output_csv: Path, class_names: dict[int, str]) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    ordered = [
        "model",
        "mAP50",
        "mAP50_95",
        "mAR",
        "mIoU",
        "F1_abiotic",
        "F1_insect",
        "F1_disease",
        "params_m",
        "size_mb",
        "latency_ms",
        "weights",
        "pr_curve_figure",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ordered)
        writer.writeheader()
        for row in rows:
            out = {
                "model": row["model"],
                "mAP50": row["mAP50"],
                "mAP50_95": row["mAP50_95"],
                "mAR": row["mAR"],
                "mIoU": row["mIoU"],
                "params_m": row["params_m"],
                "size_mb": row["size_mb"],
                "latency_ms": row["latency_ms"],
                "weights": row["weights"],
                "pr_curve_figure": row["pr_curve_figure"],
            }

            for cid, cname in class_names.items():
                key = f"F1_{cname}"
                out[key] = row["f1_per_class"].get(cid, {}).get("f1", 0.0)

            writer.writerow(out)


def parse_model_paths(raw_items: list[str]) -> dict[str, Path]:
    paths = {}
    for item in raw_items:
        if "=" not in item:
            raise ValueError(f"Invalid model mapping '{item}'. Use name=path format.")
        name, path = item.split("=", 1)
        paths[name.strip()] = Path(path.strip()).resolve()
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate YOLO runs with custom mIoU/F1 metrics.")
    parser.add_argument("--data", default="configs/dataset.yaml")
    parser.add_argument("--output-dir", default="artifacts/eval")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help=(
            "Model mapping entries in the form name=path_to_best.pt, "
            "for example e0a=runs/detect/e0a_yolov5s/weights/best.pt"
        ),
    )
    args = parser.parse_args()

    data_yaml = Path(args.data).resolve()
    output_dir = Path(args.output_dir).resolve()
    model_map = parse_model_paths(args.models)

    if not data_yaml.exists():
        raise FileNotFoundError(f"Data yaml not found: {data_yaml}")

    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = {0: "abiotic", 1: "insect", 2: "disease"}
    rows: list[dict[str, Any]] = []
    details: dict[str, Any] = defaultdict(dict)

    for model_name, weight_path in model_map.items():
        if not weight_path.exists():
            raise FileNotFoundError(f"Missing weights for {model_name}: {weight_path}")

        row = evaluate_model(
            model_name=model_name,
            weight_path=weight_path,
            data_yaml=data_yaml,
            output_root=output_dir,
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            batch=args.batch,
        )
        rows.append(row)
        details[model_name] = row

    details_path = output_dir / "metrics_details.json"
    details_path.write_text(json.dumps(details, indent=2), encoding="utf-8")

    csv_path = output_dir / "comparison_table.csv"
    write_summary_csv(rows=rows, output_csv=csv_path, class_names=class_names)

    print(f"Wrote details JSON: {details_path}")
    print(f"Wrote comparison CSV: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
