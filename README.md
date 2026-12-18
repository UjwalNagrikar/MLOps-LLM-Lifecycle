# Enterprise MLOps & LLM Lifecycle Platform

Reference implementation for fine-tuning Qwen2.5-1.5B-Instruct with LoRA, evaluating and registering model artifacts, then deploying approved artifacts with KServe and vLLM.

> This repository is an implementation scaffold, not a claim that a model has been trained or evaluated. Metrics are produced only by running the supplied commands on real data and model outputs. Cloud resources, GPU capacity, and model licenses must be reviewed before production use.

## Architecture

```mermaid
flowchart LR
  HF[Hugging Face dataset] -->|prepare + validate| DVC[DVC versioned train/eval data]
  DVC -->|S3 / MinIO| OBJ[(Object storage)]
  DVC -->|pipeline| TRAIN[Transformers + PEFT LoRA/QLoRA]
  TRAIN -->|params, metrics, model| MLFLOW[MLflow tracking + registry]
  TRAIN --> EVAL[Held-out generation evaluation]
  EVAL --> GATE{Quality gates pass?}
  GATE -->|no| STOP[Do not promote]
  GATE -->|yes| REG[MLflow production alias]
  REG -->|approved artifact| S3[(S3 model bucket)]
  S3 --> KS[KServe canary]
  KS --> VLLM[vLLM OpenAI-compatible server]
  VLLM --> GW[Telemetry gateway]
  GW --> PROM[Prometheus]
  PROM --> GRAF[Grafana]
  AIR[Airflow schedule] --> KFP[Kubeflow Pipelines]
  KFP --> DVC
  KFP --> TRAIN
  ARGO[Argo CD] --> KS
  TF[Terraform] --> EKS[AWS EKS + S3]
```

### Repository map

| Directory | Responsibility |
|---|---|
| `data/` | Dataset download, normalization, validation, and DVC configuration |
| `training/`, `evaluation/` | LoRA/QLoRA training, held-out evaluation, quality gates, promotion |
| `mlflow/`, `pipelines/`, `kubeflow/`, `airflow/` | Experiment tracking and orchestration |
| `serving/`, `kubernetes/` | OpenAI-compatible telemetry gateway, KServe/vLLM and deployment resources |
| `terraform/` | Reusable S3 storage and EKS infrastructure modules |
| `monitoring/` | Prometheus scraping and Grafana dashboards |
| `ci-cd/`, `.github/workflows/` | CI validation and image build |
| `tests/`, `documentation/` | Focused tests and operational guides |

## Local setup

Requirements: Docker Desktop with Compose, Git, Python 3.11, and (for dataset/training commands) a Python environment with the pinned project dependencies. CPU mode is supported for smoke tests and small models; Qwen2.5-1.5B fine-tuning is resource-intensive. A CUDA GPU is strongly recommended for meaningful training.

1. Copy `.env.example` to `.env`; change credentials before sharing the environment.
2. Start local tracking and S3-compatible storage:

   ```powershell
   docker compose up -d minio minio-init mlflow
   ```

   MinIO console: `http://localhost:9001`; MLflow: `http://localhost:5000`.
3. If this checkout is not already a Git repository, run `git init`. Install the pinned dependencies and configure DVC's local MinIO endpoint:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -e ".[dev,training,data]"
   dvc remote modify --local storage endpointurl http://localhost:9000
   ```
4. Configure DVC credentials in the environment (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_DEFAULT_REGION`) using the local values in `.env`, then prepare and version a bounded dataset. The generated splits are 80/10/10 by default (train/validation/test):

   ```powershell
   $env:AWS_ACCESS_KEY_ID = "minioadmin"
   $env:AWS_SECRET_ACCESS_KEY = "minioadmin123"
   $env:AWS_DEFAULT_REGION = "us-east-1"
   python -m ml_platform.data --max-samples 2000
   dvc add data/processed
   dvc push
   ```

   The downloader defaults to `HuggingFaceH4/ultrachat_200k`, split `train_sft`; override via flags. Review the dataset license and terms before use.

## Training and evaluation

Before running evaluation, set `EVAL_MIN_TOKEN_F1` and/or `EVAL_MIN_EXACT_MATCH` to numeric thresholds approved for the task; absent thresholds intentionally fail closed.

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
$env:MLFLOW_S3_ENDPOINT_URL = "http://localhost:9000"
python -m ml_platform.training --train data/processed/train.jsonl --validation data/processed/validation.jsonl --dvc-pointer data/processed.dvc --output-dir artifacts/qwen-lora
$runInfo = Get-Content artifacts/qwen-lora/run-info.json | ConvertFrom-Json
python -m ml_platform.evaluation --base-model Qwen/Qwen2.5-1.5B-Instruct --adapter artifacts/qwen-lora/adapter --test data/processed/test.jsonl --output artifacts/evaluation.json --run-id $runInfo.run_id
python -m ml_platform.promote --model-name $runInfo.model_name --run-id $runInfo.run_id --evaluation-json artifacts/evaluation.json --s3-prefix s3://mlops-models/approved
```

Training uses only assistant-response tokens as targets and uses validation loss for checkpoint selection; the test split is reserved for final evaluation. Evaluation reports exact match, token F1, and observed sample count. Promotion verifies that report against MLflow, downloads the registered merged artifact, publishes it under a content-addressed S3 prefix, and only then assigns the production alias. For local MinIO promotion, export the MinIO AWS credentials and set `MLFLOW_S3_ENDPOINT_URL=http://localhost:9000`; use the Terraform model bucket in AWS. If you pinned `--base-model-revision` during training, pass the same revision to evaluation. `--qlora` enables 4-bit quantization and requires CUDA plus `bitsandbytes` (`pip install -e ".[training,qlora]"`).

The trainer logs parameters, train/validation metrics, model artifacts, and registers the model in MLflow. See [training and evaluation](documentation/training-evaluation.md) for reproducibility, limits, and promotion workflow.

## Local inference and observability

The telemetry gateway forwards requests to a separately running vLLM OpenAI-compatible endpoint. It records request counts, errors, latency, approximate prompt-size buckets, optional population stability index (PSI), and aggregate scores from trusted `/quality/feedback` labels; it never logs prompt or completion text. Start the supporting stack with `docker compose up -d` and run the gateway with `uvicorn ml_platform.gateway:app --host 0.0.0.0 --port 8080`. Point `VLLM_BASE_URL` to the vLLM endpoint. Configure `DRIFT_REFERENCE_BINS` and `DRIFT_REFERENCE_COUNTS` from an observed training-corpus profile to enable PSI; without a baseline, drift is reported as unavailable.

Prometheus: `http://localhost:9090`; Grafana: `http://localhost:3000` (local default credentials are in `.env.example`). The dashboard includes gateway latency, request rate/errors, PSI, labeled-feedback quality, and GPU utilization when the DCGM exporter is installed.

## EKS deployment

1. Configure AWS credentials and review Terraform variables, region, account limits, and costs.
2. Initialize and apply `terraform/` with an environment-specific `terraform.tfvars`; the defaults are intentionally non-production placeholders.
3. Install the EKS prerequisites (KServe, Knative or serverless runtime, GPU device plugin, S3 access via IRSA, Prometheus/Grafana, and Argo CD) as described in [deployment](documentation/deployment.md).
4. Upload the evaluated and promoted merged model artifact to the private S3 model bucket. Set the immutable versioned path in `kubernetes/serving/kustomization.yaml`, replace the IRSA role ARN in the ServiceAccount manifest, and apply with `kubectl apply -k kubernetes/serving`.
5. Canary traffic starts at zero. Increase it only after observing service and quality signals; rollback by restoring the prior production artifact/alias and setting canary traffic to zero.

Terraform does not apply itself, credentials are never checked in, and cluster add-ons are not silently installed. See [deployment guide](documentation/deployment.md), [troubleshooting](documentation/troubleshooting.md), and [cost notes](documentation/costs.md).

## Validation

```powershell
pytest
ruff check .
```

Tests cover data normalization/validation and deterministic three-way splits, assistant-only target masking, explicit quality gates, drift calculations, gateway HTTP/telemetry behavior, configuration parsing, and pipeline step ordering. They do not download models or fabricate evaluation results. CI runs the same checks.

## License and security

Review the Qwen model license, dataset licensing, and organizational usage policy before training or serving. Use workload identity/IRSA and a secrets manager in AWS; do not put credentials in manifests, `.env` files committed to Git, or Terraform state shared without encryption and access controls.
