# CSE4007 DL Assignment Implementation

## Environment
Use the existing conda environment `IOT` for all commands.

## Phase 2: Data Sanity
Run:

```powershell
conda run -n IOT python src/validate_dataset.py
```

Outputs:
- `artifacts/data_sanity_report.json`
- `configs/dataset.yaml`

## Training
Run all experiments:

```powershell
conda run -n IOT python src/train.py --experiment all --device 0
```

Run everything in one go (data sanity + missing training runs + evaluation/export):

```powershell
conda run -n IOT python src/run_pipeline.py --conda-env IOT --device 0 --workers 0
```

Run a single experiment:

```powershell
conda run -n IOT python src/train.py --experiment e1 --device 0
```

Experiments:
- `e0a`: YOLOv5 baseline with `yolov5su.pt` (Ultralytics-compatible YOLOv5 family baseline)
- `e0b`: YOLOv8n baseline
- `e1`: YOLOv8n-CBAM-Lite
- `e2`: YOLOv8n-lite ablation (without CBAM)

## Evaluation and Metrics Extraction
After training, evaluate all runs and generate the final table:

```powershell
conda run -n IOT python src/evaluate.py --models \
  e0a=runs/detect/e0a_yolov5su/weights/best.pt \
  e0b=runs/detect/e0b_yolov8n/weights/best.pt \
  e1=runs/detect/e1_yolov8n_cbam_lite/weights/best.pt \
  e2=runs/detect/e2_yolov8n_lite_ablation/weights/best.pt
```

Outputs:
- `artifacts/eval/comparison_table.csv`
- `artifacts/eval/metrics_details.json`
- PR curve figure artifacts under `artifacts/eval/pr_curves/`

## Reproducibility Locks
- Seed: `42`
- Shared hyperparameters: `epochs=50`, `imgsz=640`, `batch=16`, `conf=0.25`, `iou=0.5`
- Custom run overrides (e1/e2): `lr0<=0.005`, `cos_lr=True`, `warmup_epochs=3`, `close_mosaic=10`, `patience<=20`
- Report architecture diagram tool: `draw.io`
