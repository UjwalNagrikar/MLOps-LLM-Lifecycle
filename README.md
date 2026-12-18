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

## Run locally (Windows PowerShell)

Run the following commands from the repository root. Requirements: Docker Desktop with Compose, Git, Python 3.11, and internet access to download the dataset and model. A CUDA GPU is strongly recommended for training; CPU mode is useful for tests and small smoke runs but Qwen2.5-1.5B may be slow or exceed available memory. For AWS/Kubernetes sections, install AWS CLI, Terraform, `kubectl`, and `kustomize` as well.

### 1. Start MinIO and MLflow

Compose reads `.env` for container configuration. Python commands in a PowerShell session do **not** automatically read `.env`; set their environment variables in the shell as shown below.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Edit .env and change local passwords if needed. Do not commit .env.
docker compose up -d minio minio-init mlflow
docker compose ps
```

Wait until `minio` and `mlflow` are running and `minio-init` has exited successfully. Open MinIO at `http://localhost:9001` and MLflow at `http://localhost:5000`. MinIO credentials are in `.env`; use different values outside a disposable development machine.

### 2. Create the Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev,training,data]"
```

The project requires Python `>=3.11,<3.12`. The project dependencies are pinned in `pyproject.toml`. If PowerShell blocks virtual-environment activation, invoke Python with `.\.venv\Scripts\python.exe`, DVC with `.\.venv\Scripts\dvc.exe`, and the test/lint tools with `.\.venv\Scripts\pytest.exe` and `.\.venv\Scripts\ruff.exe`.

### 3. Configure local credentials and DVC

The repository includes its DVC S3 remote configuration. Initialize Git if you downloaded a source archive rather than cloning a Git repository. The local endpoint setting is intentionally not committed.

```powershell
if (-not (Test-Path .git)) { git init }
dvc remote modify --local storage endpointurl http://localhost:9000

$env:AWS_ACCESS_KEY_ID = "minioadmin"
$env:AWS_SECRET_ACCESS_KEY = "minioadmin123"
$env:AWS_DEFAULT_REGION = "us-east-1"
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
$env:MLFLOW_S3_ENDPOINT_URL = "http://localhost:9000"
```

If you changed MinIO credentials in `.env`, set `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` to those same values here. Keep the environment variables set in this PowerShell window through dataset upload and model promotion.

### 4. Download, validate, and version the dataset

```powershell
python -m ml_platform.data `
  --dataset HuggingFaceH4/ultrachat_200k `
  --split train_sft `
  --max-samples 2000 `
  --seed 42

python -c "from pathlib import Path; from ml_platform.data import validate_jsonl; [print(f'{p}: {validate_jsonl(p)} records') for p in (Path('data/processed/train.jsonl'), Path('data/processed/validation.jsonl'), Path('data/processed/test.jsonl'))]"

dvc add data/processed
dvc push
dvc status
```

This writes `train.jsonl`, `validation.jsonl`, `test.jsonl`, and `dataset-info.json` under `data/processed`. The default split is 80/10/10 with a fixed seed; `--revision` can pin the Hugging Face dataset revision. Review the dataset license and terms before use. To persist the dataset pointer in Git:

```powershell
git add .gitignore data
git commit -m "Track prepared instruction dataset with DVC"
```

On another checkout, first configure the DVC endpoint and AWS variables as above, then restore versioned data with `dvc pull`.

### 5. Fine-tune and register the model

The standard LoRA path can run without a GPU, but CPU training of this model is resource-intensive. To try a small CPU development run, reduce the sample count in step 4 and consider a shorter sequence length with `--max-length 256`.

```powershell
python -m ml_platform.training `
  --base-model Qwen/Qwen2.5-1.5B-Instruct `
  --train data\processed\train.jsonl `
  --validation data\processed\validation.jsonl `
  --dvc-pointer data\processed.dvc `
  --output-dir artifacts\qwen-lora
```

The trainer uses assistant-response tokens as targets, selects checkpoints using validation loss, logs parameters/metrics/artifacts to MLflow, and registers the model. The output includes `adapter`, `merged`, and `run-info.json`. For reproducible runs, supply a pinned `--base-model-revision` and use the same revision during evaluation.

**Optional QLoRA:** use a compatible Linux/WSL2 NVIDIA CUDA environment, install the optional dependency, and add `--qlora`. QLoRA requires CUDA and `bitsandbytes`; it fails rather than falling back to CPU.

```powershell
python -m pip install -e ".[dev,training,data,qlora]"
python -m ml_platform.training `
  --base-model Qwen/Qwen2.5-1.5B-Instruct `
  --train data\processed\train.jsonl `
  --validation data\processed\validation.jsonl `
  --dvc-pointer data\processed.dvc `
  --output-dir artifacts\qwen-lora `
  --qlora
```

### 6. Evaluate against the held-out test set

Set at least one threshold chosen for your task. These are acceptance criteria, not example model results; there are no pre-filled thresholds or fabricated metrics in this repository. Enter a number between 0 and 1 when prompted.

```powershell
$env:EVAL_MIN_TOKEN_F1 = Read-Host "Approved minimum token F1 (0 to 1)"
# Optional second gate:
# $env:EVAL_MIN_EXACT_MATCH = Read-Host "Approved minimum exact match (0 to 1)"

$runInfo = Get-Content artifacts\qwen-lora\run-info.json -Raw | ConvertFrom-Json
python -m ml_platform.evaluation `
  --base-model Qwen/Qwen2.5-1.5B-Instruct `
  --adapter artifacts\qwen-lora\adapter `
  --test data\processed\test.jsonl `
  --output artifacts\evaluation.json `
  --run-id $runInfo.run_id
if ($LASTEXITCODE -ne 0) { throw "Evaluation failed or a quality gate did not pass; do not promote." }
$evaluationPath = "artifacts\evaluation.json"
```

Evaluation runs greedy generation and measures exact match, token F1, sample count, and generation time. It records the report and gate status against the training run in MLflow. A failed gate returns a non-zero exit code; do not promote that run. See [training and evaluation](documentation/training-evaluation.md) for metric limitations and reproducibility details.

### 7. Publish the approved model to versioned storage

For local development, Compose creates and enables versioning on the `mlops-models` MinIO bucket. Keep the credentials and `MLFLOW_S3_ENDPOINT_URL` from step 3 set.

```powershell
python -m ml_platform.promote `
  --model-name $runInfo.model_name `
  --run-id $runInfo.run_id `
  --evaluation-json artifacts\evaluation.json `
  --s3-prefix s3://mlops-models/approved
```

Promotion verifies the evaluation evidence and configured quality gates against MLflow, downloads the registered merged model, publishes it under a version- and content-addressed S3 prefix, and assigns the MLflow `production` alias only after publication succeeds. Record the serving URI printed by the command. In AWS, use the private versioned model bucket created by Terraform instead of `mlops-models`.

### 8. Run tests and lint

```powershell
pytest
ruff check .
```

These checks do not download a model or claim training/evaluation results. CI runs the same checks.

## Local inference and observability (optional)

The gateway proxies to a separate vLLM server. The repository's KServe runtime pins `vllm/vllm-openai:v0.8.5`; local vLLM requires a compatible NVIDIA GPU/container runtime (typically Linux or WSL2 with NVIDIA Container Toolkit).

In one terminal, start vLLM using the merged model produced in step 5:

```powershell
$modelPath = (Resolve-Path .\artifacts\qwen-lora\merged).Path
docker run --rm --gpus all -p 8000:8000 `
  --mount "type=bind,source=$modelPath,target=/mnt/models,readonly" `
  vllm/vllm-openai:v0.8.5 `
  --model /mnt/models --served-model-name qwen-instruct
```

In a second terminal, activate the Python environment and run the gateway. Set a local-only token so inference and feedback routes require authentication.

```powershell
.\.venv\Scripts\Activate.ps1
$env:VLLM_BASE_URL = "http://localhost:8000"
$env:GATEWAY_API_TOKEN = "replace-with-a-local-development-token"
python -m uvicorn ml_platform.gateway:app --host 0.0.0.0 --port 8080
```

In a third terminal, send a request through the gateway:

```powershell
$headers = @{ Authorization = "Bearer replace-with-a-local-development-token" }
$body = @{
  model = "qwen-instruct"
  messages = @(@{ role = "user"; content = "Say hello." })
} | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri http://localhost:8080/v1/chat/completions `
  -Method Post -ContentType "application/json" -Headers $headers -Body $body
```

Start Prometheus and Grafana with `docker compose up -d prometheus grafana`. Open Prometheus at `http://localhost:9090` and Grafana at `http://localhost:3000`; local Grafana credentials are in `.env.example`. The gateway exports request counts, errors, latency, approximate prompt-size telemetry, and aggregate labeled-feedback scores; it does not log prompt or completion text. Configure valid `DRIFT_REFERENCE_BINS` and `DRIFT_REFERENCE_COUNTS` from an observed training-corpus profile to enable PSI. The `/quality/feedback` endpoint accepts sensitive reference text, so protect it and submit only trusted labels.

Stop the local containers with `docker compose down`; named volumes are retained. `docker compose down --volumes` also deletes local MLflow, MinIO, Prometheus, and Grafana data.

## Kubeflow Pipelines and Airflow (optional)

The KFP pipeline runs data preparation, DVC versioning, training, and evaluation inside a Kubernetes pod. It requires a reachable MLflow endpoint, an S3 DVC remote, the `pipeline-runner` service account with IRSA, GPU capacity, and at least one approved evaluation threshold. The pipeline image must be published to a registry visible to the cluster. `localhost` endpoints from the developer machine will not be reachable from the pod.

Install the orchestration extra locally, build and push the pipeline image, then compile and submit one run. Replace the image, endpoint, bucket, and threshold values with your environment's values:

```powershell
python -m pip install -e ".[orchestration]"
$env:MLOPS_PIPELINE_IMAGE = "ghcr.io/<owner>/enterprise-mlops-platform:0.1.0"
docker login ghcr.io -u "<github-user>"
docker build -t $env:MLOPS_PIPELINE_IMAGE -f Dockerfile .
docker push $env:MLOPS_PIPELINE_IMAGE

$env:KFP_ENDPOINT = "https://<reachable-kubeflow-pipelines-endpoint>"
$env:MLFLOW_TRACKING_URI = "https://<reachable-mlflow-endpoint>"
$env:DVC_REMOTE_URL = "s3://<terraform-dvc-bucket>/dvc"
$env:EVAL_MIN_TOKEN_F1 = Read-Host "Approved minimum token F1 (0 to 1)"
$env:TRAINING_MODE = "lora"
$env:GPU_COUNT = "1"
python kubeflow\pipeline.py
python airflow\launch_kfp.py
```

Replace the placeholder values before running the commands. `docker login` prompts for registry credentials; use a short-lived token with package-write access. Use `TRAINING_MODE=qlora` only if the published image includes the `qlora` extra and the cluster's GPU/CUDA setup supports it. The launcher submits a run; it does not promote the result.

After the run finishes and its evaluation gate passes, use the MLflow run ID shown in the KFP/MLflow UI to retrieve the logged release files and promote from an environment with model-bucket write access:

```powershell
$runId = Read-Host "Passing MLflow run ID"
python -c "from mlflow import MlflowClient; c=MlflowClient(); c.download_artifacts('$runId', 'run-info.json', 'artifacts/release'); c.download_artifacts('$runId', 'evaluation/evaluation.json', 'artifacts/release')"
$runInfo = Get-Content artifacts\release\run-info.json -Raw | ConvertFrom-Json
$evaluationPath = "artifacts\release\evaluation\evaluation.json"
python -m ml_platform.promote `
  --model-name $runInfo.model_name `
  --run-id $runInfo.run_id `
  --evaluation-json $evaluationPath `
  --s3-prefix "s3://<terraform-model-bucket>/approved"
```

Keep the `MLFLOW_TRACKING_URI`, AWS credentials/role, and model-bucket write access configured for that shell. Do not promote if the MLflow run does not show a passing gate.

The Airflow DAG is in `airflow/dags/qwen_lifecycle.py`; it invokes the same compile-and-submit launcher. Install `airflow/requirements.txt` in a supported Linux Airflow environment using the matching official Airflow constraints file, mount this repository at `/opt/mlops`, and configure non-empty DAG parameters for the KFP image, KFP endpoint, MLflow URI, DVC URI, and quality threshold. The repository does not include an Airflow Compose stack or install cluster prerequisites automatically.

## AWS EKS deployment

The Terraform example creates an EKS cluster, DVC and model buckets, and IRSA roles. It does not install KServe, Kubeflow, Argo CD, Prometheus/Grafana, Knative, or NVIDIA device plugins. Review [deployment](documentation/deployment.md) and [cost notes](documentation/costs.md) first; EKS, NAT, GPU, and storage incur charges.

1. Configure AWS credentials and verify the target account. Copy and edit the Terraform variables:

   ```powershell
   aws sts get-caller-identity
   Copy-Item terraform\terraform.tfvars.example terraform\terraform.tfvars
   notepad terraform\terraform.tfvars
   # Enable/configure gpu_node_groups in terraform.tfvars if KServe will serve on GPU nodes.
   Set-Location terraform
   terraform init
   terraform fmt -check -recursive
   terraform validate
   terraform plan -out=dev.tfplan
   # Review the plan before applying; this creates billable AWS resources.
   terraform apply dev.tfplan
   $cluster = terraform output -raw cluster_name
   $dvcBucket = terraform output -raw dvc_bucket_name
   $modelBucket = terraform output -raw model_bucket_name
   $dvcRole = terraform output -raw dvc_writer_role_arn
   $modelRole = terraform output -raw model_reader_role_arn
   # Match this value to aws_region in terraform.tfvars.
   $region = "us-west-2"
   aws eks update-kubeconfig --region $region --name $cluster
   kubectl get nodes
   Set-Location ..
   ```

2. Install and configure the cluster prerequisites for the KServe version you select: Kubeflow Pipelines, KServe/vLLM runtime, GPU device plugin and GPU nodes, Argo CD, and Prometheus/Grafana. Validate installed CRDs and runtime compatibility in staging.
3. Replace the role ARN placeholders in `kubernetes\kubeflow\pipeline-serviceaccount.yaml` and `kubernetes\serving\model-reader-serviceaccount.yaml` with `$dvcRole` and `$modelRole`. Apply those manifests after creating their namespaces in step 7. Configure the pipeline run to use `pipeline-runner` in namespace `kubeflow`; DVC uses its IRSA role.
4. Build and push the pipeline and gateway images to a private registry. For GHCR, authenticate with `docker login ghcr.io -u "<github-user>"` and push with these commands after replacing the registry path:

   ```powershell
   $registry = "ghcr.io/<owner>/enterprise-mlops-platform:0.1.0"
   docker build -t $registry -f Dockerfile .
   docker push $registry
   $gatewayImage = "ghcr.io/<owner>/enterprise-mlops-platform:0.1.0-gateway"
   docker build -t $gatewayImage -f serving\Dockerfile .
   docker push $gatewayImage
   ```

   Update image references in `kubernetes\monitoring\gateway-deployment.yaml`, `kubernetes\monitoring\canary-rollback.yaml`, and `kubernetes\argocd\application.yaml`. The example references are placeholders.
5. Promote a passing evaluation to the Terraform model bucket from an authenticated environment with narrowly scoped S3 write access:

   ```powershell
   # For a KFP run, download run-info.json and evaluation/evaluation.json as shown above.
   # For the local workflow, $evaluationPath is set in step 6.
   # The MLflow server must be reachable and AWS credentials must allow model-bucket writes.
   Remove-Item Env:MLFLOW_S3_ENDPOINT_URL -ErrorAction SilentlyContinue
   python -m ml_platform.promote `
     --model-name $runInfo.model_name `
     --run-id $runInfo.run_id `
     --evaluation-json $evaluationPath `
     --s3-prefix "s3://$modelBucket/approved"
   ```

   Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and `AWS_DEFAULT_REGION` using a secure credential provider, and set `MLFLOW_TRACKING_URI` to the correct tracking server. Do not point `MLFLOW_S3_ENDPOINT_URL` at local MinIO when publishing to AWS; the publisher uses that variable as the S3 endpoint. Do not put credentials in manifests or commit `.env`/`terraform.tfvars`.
6. Copy the exact immutable `serving_storage_uri` recorded on the promoted MLflow model version into `model-storage-uri` in `kubernetes\serving\kustomization.yaml`. Update the Argo CD repository URL in `kubernetes\argocd\application.yaml`, commit/push the reviewed Git change, and apply the Application manifest:

   ```powershell
   kubectl apply -f kubernetes\argocd\application.yaml
   ```

   For a direct staging apply instead of GitOps, use `kubectl apply -k kubernetes\serving` and skip the Argo CD sync.
7. Create the `ml-serving` namespace if it does not already exist. Provision `inference-gateway-auth` (and `inference-backend-auth` if backend authentication is enabled) using your approved secret manager before applying the gateway deployment; the gateway auth secret is required by its manifest. Then apply the manifests after confirming image names and network-policy namespace selectors:

   ```powershell
   kubectl create namespace ml-serving --dry-run=client -o yaml | kubectl apply -f -
   kubectl create namespace kubeflow --dry-run=client -o yaml | kubectl apply -f -
   kubectl apply -f kubernetes\kubeflow\pipeline-serviceaccount.yaml
   kubectl apply -f kubernetes\monitoring\gateway-deployment.yaml
   kubectl apply -f kubernetes\monitoring\gateway-networkpolicy.yaml
   kubectl get inferenceservice -n ml-serving
   kubectl get pods,services -n ml-serving
   ```

   For a direct staging deployment, also run `kubectl apply -k kubernetes\serving`; Argo CD users should let the Application sync that path. Apply `kubernetes\monitoring\servicemonitors.yaml` and `kubernetes\monitoring\canary-rollback.yaml` only after installing the Prometheus Operator and reviewing their image, RBAC, and Prometheus endpoint settings. Canary traffic starts at zero; increase it only after observing service and quality signals. Keep the previous immutable artifact available for rollback.

Terraform commands, resource names, and manifest schemas are environment-specific. See [deployment guide](documentation/deployment.md), [troubleshooting](documentation/troubleshooting.md), and [cost notes](documentation/costs.md) before using a cloud account.

## License and security

Review the Qwen model license, dataset licensing, and organizational usage policy before training or serving. Use workload identity/IRSA and a secrets manager in AWS; do not put credentials in manifests, `.env` files committed to Git, or Terraform state shared without encryption and access controls.
