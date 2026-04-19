from __future__ import annotations

import argparse
import importlib
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from model_bifpn_cbam import register_custom_modules


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> str:
    requested = str(requested).strip().lower()
    if requested == "cpu":
        return "cpu"

    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available in the active environment. Falling back to device=cpu.")
        return "cpu"

    return requested


def build_experiment_config(project_root: Path) -> dict[str, dict[str, str]]:
    return {
        "e0a": {
            "model": "yolov5su.pt",
            "name": "e0a_yolov5su",
            "kind": "baseline",
        },
        "e0b": {
            "model": str(project_root / "Models" / "yolov8n.pt"),
            "name": "e0b_yolov8n",
            "kind": "baseline",
        },
        "e1": {
            "model": str(project_root / "configs" / "yolov8n_bifpn_cbam_res.yaml"),
            "pretrained": str(project_root / "Models" / "yolov8n.pt"),
            "name": "e1_yolov8n_cbam_lite",
            "kind": "custom_cbam",
        },
        "e2": {
            "model": str(project_root / "configs" / "yolov8n_bifpn_res.yaml"),
            "pretrained": str(project_root / "Models" / "yolov8n.pt"),
            "name": "e2_yolov8n_lite_ablation",
            "kind": "custom",
        },
    }


def get_experiment_train_kwargs(cfg: dict[str, str], base_kwargs: dict) -> dict:
    exp_kwargs = dict(base_kwargs)

    # The custom variants introduce new modules; using a gentler schedule improves stability.
    if cfg["kind"] in {"custom", "custom_cbam"}:
        exp_kwargs["optimizer"] = "AdamW"
        exp_kwargs["lr0"] = min(float(exp_kwargs["lr0"]), 0.0015)
        exp_kwargs["lrf"] = 0.05
        exp_kwargs["cos_lr"] = True
        exp_kwargs["warmup_epochs"] = 3.0
        exp_kwargs["close_mosaic"] = 10
        exp_kwargs["patience"] = min(int(exp_kwargs["patience"]), 20)

    return exp_kwargs


def build_model(cfg: dict[str, str]) -> YOLO:
    kind = cfg["kind"]
    model_src = cfg["model"]

    if kind == "custom_cbam":
        register_custom_modules()
        model = YOLO(model_src)
        model = model.load(cfg["pretrained"])
        remap_detect_head_weights(model=model, checkpoint=cfg["pretrained"], src_index=22, dst_index=25)
        return model

    if kind == "custom":
        model = YOLO(model_src)
        return model.load(cfg["pretrained"])

    if kind == "baseline" and Path(model_src).name.lower() == "yolov5s.pt":
        # Compatibility for legacy YOLOv5 checkpoints under recent PyTorch defaults.
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

        project_root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(project_root))

        try:
            models_pkg = importlib.import_module("Models")
            sys.modules.setdefault("models", models_pkg)
            for sub in ("yolo", "common", "experimental"):
                sys.modules.setdefault(f"models.{sub}", importlib.import_module(f"Models.{sub}"))
        except Exception as exc:
            print(f"WARNING: YOLOv5 legacy alias registration failed: {exc}")

    return YOLO(model_src)


def remap_detect_head_weights(model: YOLO, checkpoint: str, src_index: int, dst_index: int) -> None:
    """Copy detect head weights from a baseline checkpoint when layer indices differ."""

    try:
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except Exception as exc:
        print(f"WARNING: Could not load checkpoint for detect remap: {exc}")
        return

    if isinstance(ckpt, dict) and "model" in ckpt and hasattr(ckpt["model"], "state_dict"):
        src_state = ckpt["model"].float().state_dict()
    elif isinstance(ckpt, dict):
        src_state = ckpt
    else:
        print("WARNING: Unsupported checkpoint format for detect remap.")
        return

    dst_state = model.model.state_dict()
    remap: dict[str, torch.Tensor] = {}
    src_prefix = f"model.{src_index}."
    dst_prefix = f"model.{dst_index}."

    for key, value in src_state.items():
        if not key.startswith(src_prefix):
            continue
        dst_key = key.replace(src_prefix, dst_prefix, 1)
        if dst_key in dst_state and tuple(dst_state[dst_key].shape) == tuple(value.shape):
            remap[dst_key] = value

    if not remap:
        print("WARNING: No detect head tensors were remapped.")
        return

    model.model.load_state_dict(remap, strict=False)
    print(f"Remapped detect tensors: {len(remap)} from layer {src_index} -> {dst_index}")


def run_experiment(exp_key: str, cfg: dict[str, str], train_kwargs: dict) -> Path:
    cfg_to_use = dict(cfg)
    if cfg_to_use["kind"] in {"custom", "custom_cbam"}:
        baseline_best = Path(train_kwargs["project"]) / "e0b_yolov8n" / "weights" / "best.pt"
        if baseline_best.exists():
            cfg_to_use["pretrained"] = str(baseline_best)
            print(f"Warm-starting {exp_key} from baseline checkpoint: {baseline_best}")

    print(f"\\n=== Running {exp_key}: {cfg_to_use['name']} ===")
    model = build_model(cfg_to_use)
    exp_train_kwargs = get_experiment_train_kwargs(cfg=cfg, base_kwargs=train_kwargs)
    results = model.train(name=cfg_to_use["name"], **exp_train_kwargs)
    save_dir = Path(results.save_dir)
    print(f"Saved run: {save_dir}")
    return save_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Train baselines and custom YOLO variants.")
    parser.add_argument("--experiment", default="all", choices=["all", "e0a", "e0b", "e1", "e2"])
    parser.add_argument("--data", default="configs/dataset.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--fraction", type=float, default=1.0)
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    data_path = (project_root / args.data).resolve()
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset yaml not found: {data_path}")

    exp_cfg = build_experiment_config(project_root)
    exp_order = ["e0a", "e0b", "e1", "e2"] if args.experiment == "all" else [args.experiment]

    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "conf": args.conf,
        "iou": args.iou,
        "seed": args.seed,
        "deterministic": True,
        "device": resolve_device(args.device),
        "workers": args.workers,
        "project": str((project_root / args.project).resolve()),
        "exist_ok": True,
        "patience": args.patience,
        "fraction": args.fraction,
        "plots": True,
        "verbose": True,
    }

    set_global_seed(args.seed)

    save_dirs: dict[str, str] = {}
    for exp_key in exp_order:
        cfg = exp_cfg[exp_key]
        run_dir = run_experiment(exp_key, cfg, train_kwargs)
        save_dirs[exp_key] = str(run_dir)

    print("\\n=== Completed experiments ===")
    for exp_key in exp_order:
        print(f"{exp_key}: {save_dirs[exp_key]}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
