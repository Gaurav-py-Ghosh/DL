from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], cwd: Path) -> None:
    print("\n$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def build_python_cmd(conda_env: str) -> list[str]:
    if conda_env:
        return ["conda", "run", "-n", conda_env, "python"]
    return [sys.executable]


def results_line_count(results_csv: Path) -> int:
    if not results_csv.exists():
        return 0
    with results_csv.open("r", encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.reader(f))


def is_experiment_complete(run_dir: Path, epochs: int) -> bool:
    results_csv = run_dir / "results.csv"
    best_pt = run_dir / "weights" / "best.pt"
    if not results_csv.exists() or not best_pt.exists():
        return False

    # results.csv has header + one row per epoch.
    return results_line_count(results_csv) >= (epochs + 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run full YOLO pipeline in one go: train + evaluate/export.")
    parser.add_argument("--project", default="runs/detect_final")
    parser.add_argument("--conda-env", default="IOT")
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--output-dir", default="artifacts/eval")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    train_script = root / "src" / "train.py"
    eval_script = root / "src" / "evaluate.py"
    data_sanity_script = root / "src" / "validate_dataset.py"
    project_dir = (root / args.project).resolve()
    python_cmd = build_python_cmd(args.conda_env)

    experiments = [
        ("e0a", "e0a_yolov5su"),
        ("e0b", "e0b_yolov8n"),
        ("e1", "e1_yolov8n_cbam_lite"),
        ("e2", "e2_yolov8n_lite_ablation"),
    ]

    print("=== Phase 2: Data Sanity ===")
    run_cmd([*python_cmd, str(data_sanity_script)], cwd=root)

    print("\n=== Training Sequence ===")
    for exp_key, run_name in experiments:
        run_dir = project_dir / run_name
        if is_experiment_complete(run_dir=run_dir, epochs=args.epochs):
            print(f"SKIP {exp_key}: {run_name} already complete")
            continue

        print(f"RUN  {exp_key}: {run_name}")
        run_cmd(
            [
                *python_cmd,
                str(train_script),
                "--experiment",
                exp_key,
                "--project",
                args.project,
                "--device",
                str(args.device),
                "--workers",
                str(args.workers),
                "--epochs",
                str(args.epochs),
                "--imgsz",
                str(args.imgsz),
                "--batch",
                str(args.batch),
                "--lr0",
                str(args.lr0),
                "--conf",
                str(args.conf),
                "--iou",
                str(args.iou),
                "--seed",
                str(args.seed),
                "--patience",
                str(args.patience),
            ],
            cwd=root,
        )

    print("\n=== Evaluation/Export ===")
    model_args = [
        f"e0a={project_dir / 'e0a_yolov5su' / 'weights' / 'best.pt'}",
        f"e0b={project_dir / 'e0b_yolov8n' / 'weights' / 'best.pt'}",
        f"e1={project_dir / 'e1_yolov8n_cbam_lite' / 'weights' / 'best.pt'}",
        f"e2={project_dir / 'e2_yolov8n_lite_ablation' / 'weights' / 'best.pt'}",
    ]

    run_cmd(
        [
            *python_cmd,
            str(eval_script),
            "--data",
            str(root / "configs" / "dataset.yaml"),
            "--output-dir",
            str(root / args.output_dir),
            "--conf",
            str(args.conf),
            "--iou",
            str(args.iou),
            "--imgsz",
            str(args.imgsz),
            "--batch",
            str(args.batch),
            "--models",
            *model_args,
        ],
        cwd=root,
    )

    print("\nPipeline complete.")
    print(f"Comparison table: {root / args.output_dir / 'comparison_table.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
