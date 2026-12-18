"""Compile and submit a Kubeflow pipeline using Airflow run parameters."""

from __future__ import annotations

import os
from pathlib import Path

from kfp import Client


def main() -> None:
    gpu_count = int(os.getenv("GPU_COUNT", "1"))
    if gpu_count < 1:
        raise ValueError("GPU_COUNT must be at least one for the Kubeflow training component")
    arguments: dict[str, str | int] = {
        "max_samples": int(os.getenv("MAX_SAMPLES", "2000")),
        "dataset_revision": os.getenv("DATASET_REVISION", ""),
        "base_model_revision": os.getenv("BASE_MODEL_REVISION", ""),
        "mlflow_tracking_uri": os.getenv("MLFLOW_TRACKING_URI", ""),
        "eval_min_token_f1": os.getenv("EVAL_MIN_TOKEN_F1", ""),
        "eval_min_exact_match": os.getenv("EVAL_MIN_EXACT_MATCH", ""),
        "dvc_remote_url": os.getenv("DVC_REMOTE_URL", ""),
        "training_mode": os.getenv("TRAINING_MODE", "qlora"),
        "gpu_count": gpu_count,
    }
    pipeline_package = Path("kubeflow/qwen_pipeline.yaml")
    if not pipeline_package.is_file():
        raise FileNotFoundError(f"Kubeflow pipeline package was not generated: {pipeline_package}")
    endpoint = os.getenv("KFP_ENDPOINT")
    if not endpoint:
        raise ValueError("KFP_ENDPOINT is required")
    pipeline_image = os.getenv("MLOPS_PIPELINE_IMAGE", "")
    if not pipeline_image or "REPLACE_OWNER" in pipeline_image:
        raise ValueError("MLOPS_PIPELINE_IMAGE must name the published pipeline image")
    if not arguments["dvc_remote_url"]:
        raise ValueError("DVC_REMOTE_URL must identify the environment's DVC object store")
    if not arguments["mlflow_tracking_uri"]:
        raise ValueError("MLFLOW_TRACKING_URI is required for experiment tracking")
    if not arguments["eval_min_token_f1"] and not arguments["eval_min_exact_match"]:
        raise ValueError("at least one approved evaluation quality threshold is required")
    Client(host=endpoint).create_run_from_pipeline_package(
        str(pipeline_package), arguments=arguments
    )


if __name__ == "__main__":
    main()
