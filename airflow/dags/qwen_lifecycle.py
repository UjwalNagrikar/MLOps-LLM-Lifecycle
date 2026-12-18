"""Schedule quality-gated Qwen training runs through Kubeflow Pipelines."""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="qwen_lora_lifecycle",
    description="Launch the versioned Qwen lifecycle pipeline",
    start_date=datetime(2025, 1, 1),
    schedule="0 2 * * 1",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=10)},
    tags=["mlops", "qwen"],
) as dag:
    launch_pipeline = BashOperator(
        task_id="launch_kubeflow_pipeline",
        bash_command=(
            "python kubeflow/pipeline.py && python airflow/launch_kfp.py"
        ),
        cwd="/opt/mlops",
        env={
            "MAX_SAMPLES": "{{ params.max_samples }}",
            "DATASET_REVISION": "{{ params.dataset_revision }}",
            "BASE_MODEL_REVISION": "{{ params.base_model_revision }}",
            "MLFLOW_TRACKING_URI": "{{ params.mlflow_tracking_uri }}",
            "EVAL_MIN_TOKEN_F1": "{{ params.eval_min_token_f1 }}",
            "EVAL_MIN_EXACT_MATCH": "{{ params.eval_min_exact_match }}",
            "DVC_REMOTE_URL": "{{ params.dvc_remote_url }}",
            "TRAINING_MODE": "{{ params.training_mode }}",
            "GPU_COUNT": "{{ params.gpu_count }}",
            "MLOPS_PIPELINE_IMAGE": "{{ params.pipeline_image }}",
        },
        append_env=True,
        params={
            "max_samples": 2000,
            "dataset_revision": "",
            "base_model_revision": "",
            "mlflow_tracking_uri": "",
            "eval_min_token_f1": "",
            "eval_min_exact_match": "",
            "dvc_remote_url": "",
            "training_mode": "qlora",
            "gpu_count": 1,
            "pipeline_image": "ghcr.io/REPLACE_OWNER/enterprise-mlops-platform:0.1.0",
        },
    )
