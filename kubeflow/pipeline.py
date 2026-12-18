"""Kubeflow Pipelines definition for dataset preparation and LoRA training."""

import os

from kfp import compiler, dsl

IMAGE = os.getenv("MLOPS_PIPELINE_IMAGE", "ghcr.io/REPLACE_OWNER/enterprise-mlops-platform:0.1.0")


@dsl.container_component
def run_lifecycle(
    max_samples: int,
    base_model: str,
    dataset_revision: str,
    base_model_revision: str,
    dvc_remote_url: str,
    training_mode: str,
) -> dsl.ContainerSpec:
    args = [
        "--max-samples",
        max_samples,
        "--dataset-revision",
        dataset_revision,
        "--base-model",
        base_model,
        "--base-model-revision",
        base_model_revision,
        "--dvc-remote-url",
        dvc_remote_url,
        "--training-mode",
        training_mode,
        "--require-mlflow",
        "--version-data",
        "--evaluate-after-training",
    ]
    return dsl.ContainerSpec(
        image=IMAGE,
        command=["python", "-m", "ml_platform.pipeline"],
        args=args,
    )


@dsl.pipeline(name="qwen2.5-lora-lifecycle")
def qwen_training_pipeline(
    max_samples: int = 2000,
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    dataset_revision: str = "",
    base_model_revision: str = "",
    mlflow_tracking_uri: str = "",
    eval_min_token_f1: str = "",
    eval_min_exact_match: str = "",
    dvc_remote_url: str = "",
    training_mode: str = "qlora",
    gpu_count: int = 1,
) -> None:
    task = run_lifecycle(
        max_samples=max_samples,
        base_model=base_model,
        dataset_revision=dataset_revision,
        base_model_revision=base_model_revision,
        dvc_remote_url=dvc_remote_url,
        training_mode=training_mode,
    )
    task.set_service_account("pipeline-runner")
    task.set_cpu_request("4")
    task.set_memory_request("24Gi")
    task.set_accelerator_type("nvidia.com/gpu")
    task.set_accelerator_limit(gpu_count)
    task.set_env_variable("MLFLOW_TRACKING_URI", mlflow_tracking_uri)
    task.set_env_variable("EVAL_MIN_TOKEN_F1", eval_min_token_f1)
    task.set_env_variable("EVAL_MIN_EXACT_MATCH", eval_min_exact_match)


if __name__ == "__main__":
    if "REPLACE_OWNER" in IMAGE:
        raise RuntimeError("Set MLOPS_PIPELINE_IMAGE before compiling the Kubeflow package")
    compiler.Compiler().compile(
        qwen_training_pipeline, package_path="kubeflow/qwen_pipeline.yaml"
    )
