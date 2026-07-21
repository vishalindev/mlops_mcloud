#!/usr/bin/env python3
"""Train YOLOv5 from GitLab CI and publish the run to MLflow."""

from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path
from typing import Any



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolov5-dir", default=os.getenv("YOLOV5_REPO", ".cache/yolov5"))
    parser.add_argument("--data", default=os.getenv("DATA_YAML", "data/dataset.yaml"))
    parser.add_argument("--weights", default=os.getenv("WEIGHTS", "yolov5s.pt"))
    parser.add_argument("--epochs", type=int, default=int(os.getenv("EPOCHS", "50")))
    parser.add_argument("--batch-size", type=int, default=int(os.getenv("BATCH_SIZE", "16")))
    parser.add_argument("--img-size", type=int, default=int(os.getenv("IMG_SIZE", "640")))
    parser.add_argument("--experiment-name", default=os.getenv("MLFLOW_EXPERIMENT_NAME", "yolov5-gitlab"))
    parser.add_argument("--registered-model-name", default=os.getenv("MLFLOW_REGISTERED_MODEL_NAME"))
    parser.add_argument("--dry-run", action="store_true", help="Validate arguments without training.")
    return parser.parse_args()


def load_dataset_metadata(data_yaml: Path) -> dict[str, Any]:
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML was not found: {data_yaml}")
    try:
        import yaml
    except ModuleNotFoundError:
        metadata = minimal_dataset_yaml_parse(data_yaml)
    else:
        with data_yaml.open("r", encoding="utf-8") as handle:
            metadata = yaml.safe_load(handle) or {}
    if "train" not in metadata or "val" not in metadata or "names" not in metadata:
        raise ValueError("Dataset YAML must define train, val, and names entries.")
    return metadata


def minimal_dataset_yaml_parse(data_yaml: Path) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    names: dict[int, str] = {}
    in_names = False
    for raw_line in data_yaml.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not raw_line.startswith((" ", "\t")):
            in_names = False
        if line.startswith("names:"):
            in_names = True
            inline = line.split(":", 1)[1].strip()
            if inline.startswith("[") and inline.endswith("]"):
                metadata["names"] = [item.strip().strip("'\"") for item in inline[1:-1].split(",") if item.strip()]
            continue
        if in_names and ":" in line:
            key, value = line.strip().split(":", 1)
            if key.isdigit():
                names[int(key)] = value.strip().strip("'\"")
            continue
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip().strip("'\"")
    if names:
        metadata["names"] = names
    return metadata


def build_train_command(args: argparse.Namespace, project_dir: Path) -> list[str]:
    return [
        "python",
        str(Path(args.yolov5_dir) / "train.py"),
        "--data",
        args.data,
        "--weights",
        args.weights,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--img",
        str(args.img_size),
        "--project",
        str(project_dir),
        "--name",
        "exp",
        "--exist-ok",
    ]


def parse_results(results_file: Path) -> dict[str, float]:
    if not results_file.exists():
        return {}
    rows = [line.strip() for line in results_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) < 2:
        return {}
    headers = [column.strip() for column in rows[0].split(",")]
    values = [value.strip() for value in rows[-1].split(",")]
    metrics: dict[str, float] = {}
    for key, value in zip(headers, values):
        try:
            metrics[key] = float(value)
        except ValueError:
            continue
    return metrics


def main() -> None:
    args = parse_args()
    data_yaml = Path(args.data)
    dataset_metadata = load_dataset_metadata(data_yaml)

    if args.dry_run:
        print(f"Dry run validated dataset {data_yaml} with {len(dataset_metadata['names'])} classes.")
        return

    import mlflow

    mlflow.set_experiment(args.experiment_name)
    with mlflow.start_run(run_name=os.getenv("CI_COMMIT_SHORT_SHA", "local-yolov5")):
        mlflow.log_params(
            {
                "weights": args.weights,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "img_size": args.img_size,
                "dataset": args.data,
                "classes": len(dataset_metadata["names"]),
                "git_commit": os.getenv("CI_COMMIT_SHA", "local"),
                "git_ref": os.getenv("CI_COMMIT_REF_NAME", "local"),
            }
        )
        mlflow.log_artifact(str(data_yaml), artifact_path="dataset")

        yolov5_train = Path(args.yolov5_dir) / "train.py"
        if not yolov5_train.exists():
            raise FileNotFoundError(f"YOLOv5 train.py was not found: {yolov5_train}")

        project_dir = Path("runs/train")
        command = build_train_command(args, project_dir)
        subprocess.run(command, check=True)

        run_dir = project_dir / "exp"
        metrics = parse_results(run_dir / "results.csv")
        if metrics:
            mlflow.log_metrics(metrics)
        if run_dir.exists():
            mlflow.log_artifacts(str(run_dir), artifact_path="yolov5_run")

        best_weights = run_dir / "weights" / "best.pt"
        if best_weights.exists():
            mlflow.log_artifact(str(best_weights), artifact_path="model")
            if args.registered_model_name:
                mlflow.register_model(
                    model_uri=f"runs:/{mlflow.active_run().info.run_id}/model",
                    name=args.registered_model_name,
                )


if __name__ == "__main__":
    main()
