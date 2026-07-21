# GitLab to MLflow YOLOv5 Pipeline

This repository contains an autonomous GitLab CI/CD pipeline for training and registering a YOLOv5 object detection model with MLflow.

## What the pipeline does

1. Validates configuration and Python syntax.
2. Trains YOLOv5 from a GitLab runner.
3. Tracks parameters, metrics, model weights, and artifacts in MLflow.
4. Optionally registers the trained model in the MLflow Model Registry.

## Required GitLab CI/CD variables

Set these variables in **Settings > CI/CD > Variables**:

| Variable | Required | Description |
| --- | --- | --- |
| `MLFLOW_TRACKING_URI` | Yes | MLflow tracking server URI, for example `https://mlflow.example.com`. |
| `MLFLOW_TRACKING_USERNAME` | Optional | Username for MLflow basic authentication. |
| `MLFLOW_TRACKING_PASSWORD` | Optional | Password/token for MLflow basic authentication. |
| `MLFLOW_EXPERIMENT_NAME` | Optional | Defaults to `yolov5-gitlab`. |
| `MLFLOW_REGISTERED_MODEL_NAME` | Optional | If set, the best YOLOv5 weights are registered under this model name. |
| `DATA_YAML` | Yes for real training | Path or URL to a YOLO dataset YAML file. Defaults to `data/dataset.yaml`. |

## Quick start

1. Add your dataset config at `data/dataset.yaml`, or set `DATA_YAML` to a remote dataset YAML available to the runner.
2. Configure the MLflow variables above in GitLab.
3. Push to GitLab. The pipeline runs linting for all branches and training for branch, tag, merge request, scheduled, or manual pipelines.

## Local validation

```bash
python -m py_compile scripts/train_yolov5_mlflow.py
python scripts/train_yolov5_mlflow.py --dry-run --data data/dataset.yaml --epochs 1 --batch-size 2 --img-size 320
```

## Local training

```bash
pip install -r requirements.txt
export MLFLOW_TRACKING_URI=http://localhost:5000
python scripts/train_yolov5_mlflow.py \
  --data data/dataset.yaml \
  --epochs 50 \
  --batch-size 16 \
  --img-size 640 \
  --registered-model-name my-yolov5-model
```
