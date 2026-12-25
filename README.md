# Enterprise MLOps & LLM Lifecycle Platform

A reference implementation for preparing instruction data, fine-tuning
**Qwen2.5-1.5B-Instruct** with LoRA or QLoRA, evaluating and registering model
artifacts, publishing approved artifacts, and serving them through KServe and vLLM.

> [!IMPORTANT]
> This repository contains code and configuration templates. It does not prove a
> model has been trained, a benchmark has passed, AWS infrastructure has been
> deployed, or a production rollout has succeeded. Metrics, outputs, and expected
> verification signals below are examples of what an operator should inspect—not
> recorded results.

## Table of contents

- [Run on AWS EC2: step by step](#run-on-aws-ec2-step-by-step)
- [Architecture](#architecture)
- [Repository and support boundaries](#repository-and-support-boundaries)
- [Prerequisites](#prerequisites)
- [Repository setup](#repository-setup)
- [Local infrastructure: MinIO and MLflow](#local-infrastructure-minio-and-mlflow)
- [Dataset preparation and versioning](#dataset-preparation-and-versioning)
- [Training](#training)
- [Evaluation, registry, and promotion](#evaluation-registry-and-promotion)
- [Kubeflow Pipelines and Airflow](#kubeflow-pipelines-and-airflow)
- [Serving](#serving)
- [Monitoring](#monitoring)
- [AWS EKS deployment](#aws-eks-deployment)
- [Benchmark methodology and result templates](#benchmark-methodology-and-result-templates)
- [GPU resources and cost](#gpu-resources-and-cost)
- [Failure injection and disaster recovery](#failure-injection-and-disaster-recovery)
- [Security and limitations](#security-and-limitations)
- [Troubleshooting](#troubleshooting)
- [FAQ](#faq)
- [Screenshots](#screenshots)
- [Validation and implementation status](#validation-and-implementation-status)
- [Cleanup](#cleanup)
- [Related documentation](#related-documentation)

## Run on AWS EC2: step by step

```text
EC2 build host ──> Docker Hub ──> EKS (KServe + vLLM + gateway) <── Argo CD <── GitHub
GPU EC2 ──> train, evaluate, promote ──> S3 model bucket ──> EKS
```

> These steps were written from the code and manifests in this repository. They
> have not been run end to end on AWS. EKS, the NAT gateway and GPU instances
> cost money while they exist, so finish with [Step 12](#step-12-delete-everything).

Replace every value in `<angle brackets>`.

### Step 1. Launch the EC2 build host

| Setting | Value |
| --- | --- |
| AMI | Ubuntu Server 24.04 LTS |
| Type | `t3.large` |
| Disk | 100 GB gp3 (the training image is large) |
| Security group | SSH (22) from your IP only |
| IAM role | Permissions for Terraform (VPC, EKS, IAM, S3) and EKS access |

```bash
ssh -i <key.pem> ubuntu@<ec2-public-ip>

sudo apt-get update
sudo apt-get install -y git docker.io docker-compose-v2
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER" && newgrp docker

sudo snap install aws-cli --classic
sudo snap install kubectl --classic --channel=1.34/stable
sudo snap install terraform --classic
sudo snap install helm --classic

aws sts get-caller-identity
```

### Step 2. Clone the repository

Fork the repository first. Argo CD deploys from your fork, and you will push to it.

```bash
git clone https://github.com/<your-github-user>/MLOps-LLM-Lifecycle.git
cd MLOps-LLM-Lifecycle
```

### Step 3. Run the project on EC2

Run the tests inside a Python 3.11 container. Ubuntu 24.04 ships Python 3.12,
which this project does not support.

```bash
docker run --rm -v "$PWD":/src:ro python:3.11.11-slim sh -c \
  "cp -r /src /tmp/app && cd /tmp/app && pip install -q -e '.[dev]' && ruff check . && pytest"
```

Start MinIO, MLflow, Prometheus and Grafana:

```bash
cp .env.example .env
nano .env        # change the default passwords
docker compose up -d
docker compose ps
```

Do not open these ports in the security group. Use an SSH tunnel from your laptop:

```bash
ssh -i <key.pem> -L 5000:localhost:5000 -L 9001:localhost:9001 \
  -L 9090:localhost:9090 -L 3000:localhost:3000 ubuntu@<ec2-public-ip>
```

Then open MLflow on `:5000`, MinIO on `:9001`, Prometheus on `:9090` and Grafana on `:3000`.

### Step 4. Build the Docker images

Both images go to one Docker Hub repository, `ujwalnagrikar/mlops-llm-lifecycle`,
with a different tag for each. Run these from the project root.

```bash
export PIPELINE_IMAGE="ujwalnagrikar/mlops-llm-lifecycle:my-ml-image-1"  # training and pipeline
export GATEWAY_IMAGE="ujwalnagrikar/mlops-llm-lifecycle:my-ml-image-2"   # inference gateway

docker build -f Dockerfile -t "$PIPELINE_IMAGE" .
docker build -f serving/Dockerfile -t "$GATEWAY_IMAGE" .
docker images ujwalnagrikar/mlops-llm-lifecycle
```

Smoke-test the gateway (port 8080):

```bash
docker run -d --rm --name gw -p 127.0.0.1:8080:8080 "$GATEWAY_IMAGE"
sleep 5 && curl http://127.0.0.1:8080/health
docker stop gw
```

### Step 5. Push to Docker Hub

Keep the `ujwalnagrikar/mlops-llm-lifecycle` repository **public**. A private
repository also needs `imagePullSecrets`, which these manifests do not include.

```bash
docker login -u ujwalnagrikar    # paste a Docker Hub access token as the password
docker push "$PIPELINE_IMAGE"
docker push "$GATEWAY_IMAGE"
```

When the code changes, use new tags such as `my-ml-image-1-v2`.

### Step 6. Create the EKS cluster

```bash
cp terraform/terraform.tfvars.example terraform/terraform.tfvars
nano terraform/terraform.tfvars
```

Set your region, `cpu_instance_types = ["m7i.2xlarge"]`, and a GPU group for serving
(check your EC2 G-instance quota first):

```hcl
gpu_node_groups = {
  gpu = {
    instance_types = ["g5.2xlarge"]
    min_size       = 0
    max_size       = 1
    desired_size   = 1
  }
}
```

```bash
terraform -chdir=terraform init
terraform -chdir=terraform plan -out=dev.tfplan
terraform -chdir=terraform apply dev.tfplan
```

The Terraform code does not grant the creator access to the cluster, so add it.
`<ec2-role-name>` is the IAM role attached to this EC2 instance.

```bash
export AWS_REGION="<your-region>"
export CLUSTER="$(terraform -chdir=terraform output -raw cluster_name)"
export ACCOUNT_ID="$(aws sts get-caller-identity --query Account --output text)"
export ADMIN_ARN="arn:aws:iam::${ACCOUNT_ID}:role/<ec2-role-name>"

aws eks create-access-entry --region "$AWS_REGION" --cluster-name "$CLUSTER" \
  --principal-arn "$ADMIN_ARN"
aws eks associate-access-policy --region "$AWS_REGION" --cluster-name "$CLUSTER" \
  --principal-arn "$ADMIN_ARN" --access-scope type=cluster \
  --policy-arn arn:aws:eks::aws:cluster-access-policy/AmazonEKSClusterAdminPolicy

aws eks update-kubeconfig --region "$AWS_REGION" --name "$CLUSTER"
kubectl get nodes
```

### Step 7. Install the cluster add-ons

Check each project's compatibility notes for your EKS version before installing.

```bash
# NVIDIA device plugin (lets pods request GPUs)
helm repo add nvdp https://nvidia.github.io/k8s-device-plugin && helm repo update
helm install nvdp nvdp/nvidia-device-plugin -n nvidia-device-plugin --create-namespace

# cert-manager (required by KServe)
helm install cert-manager oci://quay.io/jetstack/charts/cert-manager \
  -n cert-manager --create-namespace --set crds.enabled=true --wait

# KServe without Knative
helm install kserve-crd oci://ghcr.io/kserve/charts/kserve-crd \
  --version v0.21.0 -n kserve --create-namespace
helm install kserve oci://ghcr.io/kserve/charts/kserve-resources \
  --version v0.21.0 -n kserve --wait \
  --set kserve.controller.deploymentMode=Standard \
  --set kserve.controller.gateway.disableIngressCreation=true

# Argo CD
kubectl create namespace argocd
kubectl apply -n argocd --server-side --force-conflicts \
  -f https://raw.githubusercontent.com/argoproj/argo-cd/stable/manifests/install.yaml
```

### Step 8. Train, evaluate and promote the model

The serving manifests need a real model in S3. The simplest route is a temporary
GPU instance.

1. Launch a `g5.xlarge` with an AWS Deep Learning Base GPU AMI (Ubuntu) and
   150 GB disk. Its IAM role needs read, write and `s3:GetBucketVersioning`
   access to the model bucket.
2. Get the bucket name on the build host:
   `terraform -chdir=terraform output -raw model_bucket_name`
3. On the GPU instance, clone your fork, then run:

```bash
cp .env.example .env && nano .env
docker compose up -d minio minio-init mlflow

export PIPELINE_IMAGE="ujwalnagrikar/mlops-llm-lifecycle:my-ml-image-1"
export MODEL_BUCKET="<model-bucket-name>"

docker run --gpus all --network host --shm-size=8g --name train \
  -e MLFLOW_TRACKING_URI=http://localhost:5000 \
  -e EVAL_MIN_TOKEN_F1="<your-threshold-between-0-and-1>" \
  -e MODEL_BUCKET="$MODEL_BUCKET" \
  "$PIPELINE_IMAGE" bash -c '
    set -e
    python -m ml_platform.pipeline --training-mode lora \
      --require-mlflow --evaluate-after-training
    RUN_ID=$(python -c "import json; print(json.load(open(\"artifacts/qwen-lora/run-info.json\"))[\"run_id\"])")
    python -m ml_platform.promote \
      --model-name qwen2.5-1.5b-instruct-lora \
      --run-id "$RUN_ID" \
      --evaluation-json artifacts/qwen-lora/evaluation.json \
      --s3-prefix "s3://$MODEL_BUCKET/qwen"'
```

The last log line shows the **serving URI** (`s3://...`). Copy it, then stop or
terminate the GPU instance. MLflow history lives on that instance, so terminating
it deletes the history. If the run fails the quality gate, nothing is promoted.

### Step 9. Deploy to Kubernetes

Back on the build host, in the shell from Steps 4 and 6, put your values into the manifests:

```bash
export MODEL_URI="<serving-uri-from-step-8>"
export REPO_URL="https://github.com/<your-github-user>/MLOps-LLM-Lifecycle.git"
export MODEL_ROLE_ARN="$(terraform -chdir=terraform output -raw model_reader_role_arn)"

sed -i "s|s3://REPLACE_WITH_APPROVED_MODEL_BUCKET/qwen/REPLACE_WITH_IMMUTABLE_VERSION/|${MODEL_URI}|" \
  kubernetes/serving/kustomization.yaml
sed -i "s|arn:aws:iam::REPLACE_WITH_ACCOUNT_ID:role/REPLACE_WITH_MODEL_READER_ROLE|${MODEL_ROLE_ARN}|" \
  kubernetes/serving/model-reader-serviceaccount.yaml
sed -i "s|https://github.com/REPLACE_ORG/REPLACE_REPO.git|${REPO_URL}|" \
  kubernetes/argocd/application.yaml
sed -i "s|ghcr.io/example-org/enterprise-mlops-platform:0.1.0-gateway|${GATEWAY_IMAGE}|" \
  kubernetes/monitoring/gateway-deployment.yaml

git diff kubernetes
git add kubernetes
git commit -m "Configure EKS deployment"
git push origin main     # use a GitHub token when asked for a password
```

### Step 10. Deploy with Argo CD (CD)

```bash
kubectl apply -f kubernetes/argocd/application.yaml
kubectl get application qwen-inference -n argocd

# Admin password for the UI (user: admin)
kubectl -n argocd get secret argocd-initial-admin-secret \
  -o jsonpath="{.data.password}" | base64 -d; echo

kubectl port-forward -n argocd svc/argocd-server 8443:443
```

From your laptop, run `ssh -i <key.pem> -L 8443:localhost:8443 ubuntu@<ec2-public-ip>`
and open `https://localhost:8443`. The app should become **Synced** and **Healthy**.

Argo CD manages only `kubernetes/serving`. Deploy the gateway separately:

```bash
export API_TOKEN="$(openssl rand -hex 32)"
kubectl create secret generic inference-gateway-auth -n ml-serving \
  --from-literal=api-token="$API_TOKEN"
kubectl apply -f kubernetes/monitoring/gateway-deployment.yaml
kubectl apply -f kubernetes/monitoring/gateway-networkpolicy.yaml
```

Check the model service's port:

```bash
kubectl get svc -n ml-serving qwen-instruct-predictor
```

If it is not `8080`, change `VLLM_BASE_URL` in `gateway-deployment.yaml` to match
and apply the file again.

To release a new model, change `model-storage-uri` in
`kubernetes/serving/kustomization.yaml`, commit and push. Argo CD applies it. To
roll back, revert that commit. The manifest's `canaryTrafficPercent` needs
KServe's Knative mode, so do not rely on canary releases with this setup.

### Step 11. Test the deployment

```bash
kubectl get inferenceservice,pods,svc -n ml-serving
kubectl port-forward -n ml-serving svc/inference-telemetry-gateway 8080:8080 &
sleep 3

curl http://127.0.0.1:8080/health
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $API_TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"qwen-instruct","messages":[{"role":"user","content":"Say hello."}]}'
```

| Problem | Check |
| --- | --- |
| Pod is `Pending` | `kubectl describe pod <pod> -n ml-serving`: GPU node, device plugin, capacity |
| Model download fails | Model URI and the role ARN on `qwen-model-reader` |
| `ImagePullBackOff` | Image name, tag, and that the Docker Hub repository is public |
| Gateway returns 502 | vLLM pod is ready and `VLLM_BASE_URL` has the right port |
| `kubectl` is unauthorized | Access entry from Step 6 |
| MinIO stays unhealthy | Change its Compose healthcheck to `["CMD", "mc", "ready", "local"]` |

Monitoring and Kubeflow Pipelines are optional; see [Monitoring](#monitoring) and
[Kubeflow Pipelines and Airflow](#kubeflow-pipelines-and-airflow). Kubeflow also
needs the Amazon EBS CSI driver and a default StorageClass for its databases.

### Step 12. Delete everything

```bash
kubectl delete -f kubernetes/argocd/application.yaml
kubectl delete inferenceservice qwen-instruct -n ml-serving
terraform -chdir=terraform destroy
```

Versioned S3 buckets must be emptied, including old versions, before they can be
deleted. Then terminate both EC2 instances and check the console for leftover
volumes and load balancers.

## Architecture

```mermaid
flowchart TD
  OP[Operator or CI] --> ORCH{Orchestrator}
  ORCH --> LOCAL[Local lifecycle CLI]
  ORCH --> AIR[Airflow DAG]
  AIR --> KFP[Kubeflow Pipelines API]

  HF[Hugging Face dataset] --> DATA[Normalize and validate]
  LOCAL --> DATA
  KFP --> DATA
  DATA --> JSONL[Train / validation / test JSONL]
  JSONL --> DVC[DVC]
  DVC --> OBJ[(S3 or MinIO data bucket)]

  JSONL --> TRAIN[Transformers + PEFT]
  TRAIN --> ADAPTER[LoRA / QLoRA adapter]
  ADAPTER --> MERGED[Merged model directory]
  TRAIN --> MLFLOW[MLflow tracking and registry]
  MERGED --> EVAL[Held-out greedy evaluation]
  JSONL --> EVAL
  EVAL --> GATE{Configured quality gate}
  GATE -->|fail| STOP[No promotion]
  GATE -->|pass| PROMOTE[Verify run, metrics, and test digest]
  MLFLOW --> PROMOTE
  PROMOTE --> RELEASE[(Versioned content-addressed model bucket)]

  RELEASE --> KS[KServe InferenceService]
  KS --> VLLM[vLLM OpenAI-compatible runtime]
  API[Client] --> GW[FastAPI gateway]
  GW --> VLLM
  GW --> PROM[Prometheus]
  GW --> OTEL[Optional OTLP collector]
  PROM --> GRAF[Grafana]
  PROM --> ROLLBACK[Canary safety CronJob]
  ROLLBACK -->|error or latency threshold breached| KS
  ARGO[Argo CD] --> KS
  TF[Terraform] --> AWS[AWS VPC / EKS / S3 / IRSA]
  AWS --> KS
```

### Component responsibilities

| Component | Implementation |
|---|---|
| Dataset handling | `src/ml_platform/data.py` normalizes supported chat/instruction records, validates JSONL, and deterministically splits data. |
| Training | `src/ml_platform/training.py` masks non-assistant tokens, trains LoRA or optional 4-bit QLoRA, selects by validation loss, exports adapter and merged weights, and logs to MLflow. |
| Evaluation | `src/ml_platform/evaluation.py` runs greedy generation and writes exact match, token F1, sample count, mean generation time, and test SHA-256. |
| Quality gates | `src/ml_platform/quality.py` requires an observed positive sample count and at least one configured metric threshold. |
| Promotion | `src/ml_platform/promote.py` checks model/run/evaluation identity and gate evidence before `src/ml_platform/artifacts.py` publishes to versioned S3 and assigns the MLflow `production` alias. |
| Orchestration | `src/ml_platform/pipeline.py` sequences local steps. `kubeflow/pipeline.py`, `airflow/launch_kfp.py`, and `airflow/dags/qwen_lifecycle.py` provide KFP compilation/submission and an Airflow launcher. |
| Inference | `src/ml_platform/gateway.py` proxies `/v1/*`, supports streaming, health/metrics/feedback routes, optional bearer auth, body limits, and telemetry. |
| Serving | `kubernetes/serving/` contains the KServe InferenceService, vLLM runtime, namespace, and model-reader service account. |
| Monitoring and rollback | `monitoring/` provides local Prometheus/Grafana configuration. `kubernetes/monitoring/` provides ServiceMonitors, DCGM exporter, gateway deployment/network policy, and a canary safety CronJob. |
| AWS | `terraform/` creates a VPC, EKS, CPU node group, optional GPU group, versioned S3 buckets, and IRSA roles. It does not install KServe, KFP, Argo CD, or the Prometheus Operator. |

## Repository and support boundaries

This guide documents Linux commands only. The project requires Python
`>=3.11,<3.12`; the Dockerfiles use Python 3.11.11 and GitHub Actions uses Ubuntu
with Python 3.11.

CUDA is **not pinned** in `pyproject.toml`, Dockerfiles, or a requirements file.
Install a PyTorch 2.6.0 build compatible with the host's NVIDIA driver and CUDA
runtime. Check the actual environment with the commands below; do not infer CUDA
support from the Python package installation alone.

This repository does not contain Helm charts or selected Helm chart versions for
KServe, Kubeflow, Argo CD, NVIDIA device plugins, or Prometheus Operator. Their
installation is a separate, version-sensitive prerequisite. Follow the upstream
installation documentation for the versions selected for your cluster.

## Prerequisites

### Local development

| Requirement | Repository-specific guidance |
|---|---|
| Python | Python 3.11 only (`>=3.11,<3.12`). |
| Git | Required to clone and to use DVC in a Git repository. |
| Docker | Docker Engine with Compose v2 (`docker compose`). Compose starts MinIO, MLflow, Prometheus, and Grafana; it does not start the gateway or vLLM. |
| Storage/network | Local disk for model/data downloads and network access to Hugging Face when downloading the dataset/model. |
| GPU (optional) | NVIDIA GPU + compatible driver/runtime for faster training and vLLM. QLoRA explicitly requires CUDA and `bitsandbytes`. |
| CPU alternative | Data preparation, unit tests, gateway, and LoRA code can run on CPU. Model training/inference may be slow or memory constrained; no minimum CPU/RAM guarantee is published. QLoRA is not a CPU fallback. |

### Cloud and Kubernetes

| Requirement | Purpose |
|---|---|
| AWS CLI credentials | Terraform provisioning, EKS kubeconfig, S3 operations. |
| Terraform `>=1.7.0` | Required by `terraform/versions.tf`. AWS provider is pinned to 5.91.0. |
| `kubectl` | Apply resources, inspect cluster, port-forward, and review rollout state. |
| Helm | Useful for installing external cluster prerequisites, but no Helm chart/repository/version is included here. |
| EKS permissions | Create/manage VPC, EKS, EC2, IAM/IRSA, S3, and related resources represented by the Terraform plan. |
| Three available AZs | Terraform selects three availability zones and declares three public/private subnets. |
| GPU node and device plugin | KFP requests a GPU; KServe requests one `nvidia.com/gpu`. The repo includes a DCGM exporter manifest, not an NVIDIA device plugin installation. |
| Cluster capacity | KFP task requests 4 CPU, 24 GiB RAM, and at least one GPU. KServe requests 4 CPU/16 GiB/one GPU and limits 8 CPU/32 GiB/one GPU. Gateway replicas request 100m CPU/256 MiB each. Allow additional EKS/system and selected add-on capacity. Concurrent train and serve workloads may require separate GPU capacity. |

The Terraform default is one `m7i.large` CPU node and no GPU node group. Therefore
the default Terraform configuration does **not** satisfy the KFP GPU requirement
or KServe GPU request without a separately configured GPU group and device plugin.

## Repository setup

**Purpose:** obtain the source and install local Python dependencies.  
**Prerequisites:** Git and Python 3.11.  
**Expected signal:** the editable package and CLI dependencies install; no model
or cloud resources are downloaded/created by this step.

### Clone

```bash
git clone https://github.com/UjwalNagrikar/MLOps-LLM-Lifecycle.git
cd MLOps-LLM-Lifecycle
```

If you already have a checkout, run subsequent commands from its repository root.

### Create environment and install dependencies

```bash
# Ubuntu 24.04 has no python3.11 package, so install it with uv
sudo snap install astral-uv --classic
uv venv --seed --python 3.11 .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,training,data]"
```

Optional extras are `qlora` and `orchestration`. Install QLoRA only in a compatible
CUDA environment:

```bash
python -m pip install -e ".[dev,training,data,qlora]"
```

For Kubeflow compilation/submission, install the orchestration extra:

```bash
python -m pip install -e ".[orchestration]"
```

### Validate the local Python setup

```bash
python --version
python -c "import torch; print('torch', torch.__version__, 'cuda_available', torch.cuda.is_available(), 'compiled_cuda', torch.version.cuda)"
pytest
ruff check .
```

`torch.cuda.is_available()` should be `True` only for an available compatible CUDA
runtime; CPU-only installation is valid for CPU workflows. A passing test run is
local unit evidence only, not a training or deployment result.

## Local infrastructure: MinIO and MLflow

**Purpose:** provide local S3-compatible buckets and experiment tracking.  
**Prerequisites:** Docker Compose v2 and repository root.  
**Expected signal:** MinIO becomes healthy, `minio-init` exits successfully, and
MLflow is reachable at port 5000.

### Configure and start Compose

The tracked `.env.example` contains local development defaults. Copy it once and
change local passwords before exposing services beyond your machine. Never commit
`.env` or use development credentials in AWS/production.

```bash
test -f .env || cp .env.example .env
# Edit .env locally and do not commit it.
docker compose up -d minio minio-init mlflow
docker compose ps
```

Compose initializes buckets `mlflow`, `mlops-data`, and `mlops-models`; versioning
is enabled on `mlops-data` and `mlops-models`. MLflow uses SQLite in a named volume
and MinIO for artifacts.

**Verify:** MinIO health check is healthy; `minio-init` has completed with exit
code 0; MLflow responds at `http://localhost:5000`; MinIO console is at
`http://localhost:9001`. Use the username/password you set in `.env`.

```bash
curl -fsS http://localhost:9000/minio/health/live
curl -I http://localhost:5000
docker compose ps
```

**Common issues:** inspect `docker compose logs minio minio-init mlflow`; confirm
ports 9000, 9001, and 5000 are available. If MinIO credentials changed, use the
same values in the Python process environment.

### Load `.env` values into the current shell

Compose reads `.env` for interpolation, but Python does not automatically load it.
The following commands load the local file into the active shell without printing
its values.

```bash
set -a
. ./.env
set +a
```

Only source a `.env` file you trust. This environment lasts only for the current
shell and its child processes.

### Configure local DVC endpoint

The committed `.dvc/config` points at `s3://mlops-data/dvc`. Configure the local
MinIO endpoint in DVC's local config so the endpoint is not committed.

```bash
dvc remote modify --local storage endpointurl http://localhost:9000
dvc remote list
```

**Expected signal:** `storage` resolves to the configured S3 URI. The endpoint
and AWS-compatible credentials must match the MinIO Compose settings loaded above.

## Dataset preparation and versioning

**Purpose:** download a dataset, normalize records, create deterministic JSONL
splits, and optionally store them with DVC.  
**Prerequisites:** installed `.[data]` extra, Hugging Face network access, local
MinIO running, and environment variables loaded if pushing to MinIO.  
**Expected signal:** non-empty train/validation/test files and `dataset-info.json`.

```bash
python -m ml_platform.data \
  --dataset HuggingFaceH4/ultrachat_200k \
  --split train_sft \
  --max-samples 2000 \
  --seed 42

python -c "from pathlib import Path; from ml_platform.data import validate_jsonl; [print(f'{p}: {validate_jsonl(p)} records') for p in (Path('data/processed/train.jsonl'), Path('data/processed/validation.jsonl'), Path('data/processed/test.jsonl'))]"
```

The dataset CLI defaults to the same dataset/split and uses a 10% validation,
10% test split and seed 42. The downloader streams up to `--max-samples`, then
splits deterministically; it requires at least three valid records. Pin the source
revision with `--revision <dataset-revision>` for repeatability. Review the
dataset's license and terms before use.

Version data:

```bash
dvc add data/processed
dvc push
dvc status
```

Add the generated `data/processed.dvc` pointer and `.gitignore` changes to Git
when intentionally versioning this dataset. `dvc status` should report no
uncommitted data changes after a successful push; exact wording depends on DVC.
To restore data on a clone, configure the local endpoint/credentials and run
`dvc pull`.

**Common issues:** invalid or empty splits fail validation; check dataset name,
split, revision, network, and dataset schema. DVC authentication failures usually
mean endpoint or AWS credential mismatch; check MinIO logs and current-shell
environment without printing credentials.

## Training

**Purpose:** fine-tune the chosen base model, log an MLflow run, and create adapter
and merged artifacts.  
**Prerequisites:** valid `train.jsonl` and `validation.jsonl`; install `.[training]`;
reachable MLflow if tracking is required; sufficient local memory/storage.

The first training run calls `AutoTokenizer.from_pretrained` and
`AutoModelForCausalLM.from_pretrained`; this downloads Qwen2.5-1.5B-Instruct
implicitly from Hugging Face unless it is already cached. There is no separate
model-download script in this repository. A model revision can be pinned with
`--base-model-revision`.
If you pin a revision, add `--base-model-revision <same-revision>` to both the
training and evaluation commands.

### LoRA training

```bash
python -m ml_platform.training \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --train data/processed/train.jsonl \
  --validation data/processed/validation.jsonl \
  --dvc-pointer data/processed.dvc \
  --output-dir artifacts/qwen-lora
```

The trainer defaults include one epoch, learning rate `2e-4`, batch size 1,
gradient accumulation 8, max sequence length 1024, LoRA rank 16/alpha 32/dropout
0.05, and seed 42. These are implementation defaults, not recommended production
hyperparameters. Use `--help` to inspect arguments before changing a run.

LoRA can use CPU code paths, but this model may train slowly or exceed available
memory. With a visible CUDA GPU, standard LoRA moves the model to CUDA. QLoRA is
explicitly rejected without CUDA and the optional `bitsandbytes` dependency:

```bash
python -m pip install -e ".[dev,training,data,qlora]"
python -m ml_platform.training \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --train data/processed/train.jsonl \
  --validation data/processed/validation.jsonl \
  --output-dir artifacts/qwen-qlora \
  --qlora
```

Run QLoRA only in a supported CUDA environment. This repository does not pin a
CUDA toolkit or a CUDA-specific PyTorch wheel index. Confirm
`torch.cuda.is_available()` and `torch.version.cuda` before training.

**Expected artifacts:** the output directory contains `adapter/`, `merged/`, and
`run-info.json`; MLflow logs run parameters/metrics/artifacts and registers the
model under the configured model name. By default that name is
`qwen2.5-1.5b-instruct-lora`. Exact GPU memory and run duration depend on hardware
and data and are not documented as results.

**Common issues:** Hugging Face access/download failure, missing files, incompatible
PyTorch/CUDA, host memory exhaustion, and MLflow endpoint/bucket errors. Check
traceback and MLflow logs; do not treat artifact directory creation alone as a
successful quality result.

## Evaluation, registry, and promotion

**Purpose:** evaluate generated answers on the held-out test split and, only if
quality evidence passes, publish the registered model.  
**Prerequisites:** training output, test split, MLflow reachable, and at least one
approved threshold for the selected task.

Set thresholds based on task-specific validation and acceptance policy. Example
syntax below uses an explicit value only to demonstrate configuration; it is not
a recommended threshold and is not an observed score.

```bash
export EVAL_MIN_TOKEN_F1="<approved-value-between-0-and-1>"
# Optional second gate:
# export EVAL_MIN_EXACT_MATCH="<approved-value-between-0-and-1>"
RUN_ID="$(python -c 'import json; print(json.load(open("artifacts/qwen-lora/run-info.json"))["run_id"])')"

# If training pinned a base-model revision, pass the same revision to evaluation.
python -m ml_platform.evaluation \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter artifacts/qwen-lora/adapter \
  --test data/processed/test.jsonl \
  --output artifacts/evaluation.json \
  --run-id "$RUN_ID"
```

The report includes the observed metric values, run ID, model/revision, test file
SHA-256, and test path. The evaluator's generation default is 256 new tokens and
greedy decoding. At least one threshold must be set; a failed gate exits non-zero
and records the gate state in the MLflow run when a run ID is supplied.

### Base-model comparison limitation

The current evaluation CLI requires `--adapter`; it does not implement a
base-model-only evaluation mode or a paired comparison report. Do not represent
the values from separate code changes or manual runs as an automated comparison.
For a valid baseline, add and test a baseline mode that evaluates the identical
test rows, prompt template, decoding settings, and hardware, then report both
outputs and revisions.

### Registry and promotion

Model registration is performed during training by MLflow's `log_model` call.
Promotion is a separate operation and requires the evaluation report to correspond
to the registered run/version. Local MinIO bucket versioning is initialized by
Compose; promotion rejects a bucket without versioning.

```bash
MODEL_NAME="$(python -c 'import json; print(json.load(open("artifacts/qwen-lora/run-info.json"))["model_name"])')"
python -m ml_platform.promote \
  --model-name "$MODEL_NAME" \
  --run-id "$RUN_ID" \
  --evaluation-json artifacts/evaluation.json \
  --s3-prefix s3://mlops-models/approved
```

For the Bash command, set `MODEL_NAME` from `run-info.json` or your registry. For
local MinIO, keep `MLFLOW_TRACKING_URI`, `MLFLOW_S3_ENDPOINT_URL`, and compatible
AWS credentials loaded in the current shell. Promotion checks run ID, model/base
revision, test SHA-256, gate tag, and metric consistency before publishing an
immutable content-addressed artifact and assigning the `production` alias.
Successful command completion is not documented as having occurred in this repo.

### Run the local sequential pipeline

The local orchestrator in `src/ml_platform/pipeline.py` runs data preparation,
optional DVC versioning, training, and optional evaluation in order. It does not
deploy or promote. Use this instead of running the separate data/training/
evaluation commands when you want a single local invocation.

```bash
export EVAL_MIN_TOKEN_F1="<approved-value-between-0-and-1>"
python -m ml_platform.pipeline \
  --max-samples 2000 \
  --dvc-remote-url s3://mlops-data/dvc \
  --base-model Qwen/Qwen2.5-1.5B-Instruct \
  --output-dir artifacts/qwen-lora \
  --training-mode lora \
  --version-data \
  --evaluate-after-training \
  --require-mlflow
```

Ensure the local DVC endpoint and MinIO/AWS-compatible credentials are configured
as above. `--require-mlflow` checks `MLFLOW_TRACKING_URI`; the evaluation threshold
is read from the environment. The command stops on a failed subprocess and leaves
promotion as a separate review step. With defaults, the output directory contains
`run-info.json`, adapter/merged model folders, and `evaluation.json`.

## Kubeflow Pipelines and Airflow

Neither a Kubeflow Pipelines control plane nor an Airflow Compose stack is included.
The pipeline file compiles a KFP package; `airflow/launch_kfp.py` submits a run
through the KFP SDK. The KFP component requests 4 CPU, 24 GiB RAM, and at least
one GPU. It runs data preparation, DVC versioning, training, and evaluation; it
does not promote.

### Compile and submit a KFP pipeline

**Prerequisites:** a running/reachable KFP endpoint; cluster image registry access;
published root Docker image; KFP dependencies; service account `pipeline-runner`
with DVC permissions; MLflow and DVC endpoints reachable from the component pod;
GPU node and device plugin; at least one approved evaluation threshold. The
launcher constructs `kfp.Client(host=...)` without repository-defined token or
credential configuration; configure a KFP endpoint/proxy compatible with that
client or add and validate authentication support before use.

Build and publish the root image from the repository root. Replace the image
placeholder with a registry path/tag you control; authenticate interactively and
never place registry tokens in README commands.

```bash
export MLOPS_PIPELINE_IMAGE="ghcr.io/<owner>/<repository>:<tag>"
docker build -t "$MLOPS_PIPELINE_IMAGE" -f Dockerfile .
docker login ghcr.io -u "<registry-user>"
docker push "$MLOPS_PIPELINE_IMAGE"
```

In the environment that can reach KFP, configure variables, then compile and
submit. The launcher checks required values and uploads/creates a run from the
generated package using `create_run_from_pipeline_package`.

```bash
export MLOPS_PIPELINE_IMAGE="ghcr.io/<owner>/<repository>:<tag>"
export KFP_ENDPOINT="https://<reachable-kfp-endpoint>"
export MLFLOW_TRACKING_URI="https://<reachable-mlflow-endpoint>"
export DVC_REMOTE_URL="s3://<dvc-bucket>/dvc"
export EVAL_MIN_TOKEN_F1="<approved-value-between-0-and-1>"
export TRAINING_MODE="lora"
export GPU_COUNT=1
python kubeflow/pipeline.py
python airflow/launch_kfp.py
```

`python kubeflow/pipeline.py` writes `kubeflow/qwen_pipeline.yaml`. The
`airflow/launch_kfp.py` launcher requires that file and submits a run. Inspect the
KFP UI/API for run state and component logs; the launcher does not print a
repository-defined success report. The KFP compiler also accepts optional
`DATASET_REVISION`, `BASE_MODEL_REVISION`, `EVAL_MIN_EXACT_MATCH`, and `MAX_SAMPLES`.
The KFP pipeline defaults to QLoRA and one GPU; choose `TRAINING_MODE=lora` for
non-quantized training (the component still requests a GPU).

**Common issues:** `MLOPS_PIPELINE_IMAGE` left at `REPLACE_OWNER`; KFP endpoint
not reachable/authenticated; missing DVC/MLflow env; no threshold; GPU unschedulable;
IRSA annotation not replaced; or model/data access denied.

### Configure and trigger the Airflow DAG

The DAG is `qwen_lora_lifecycle`, scheduled weekly at 02:00 according to its
Airflow timezone, with catchup disabled and one retry after ten minutes. It expects
the repository mounted at `/opt/mlops`, as used by its BashOperator. Airflow
worker environment must include `KFP_ENDPOINT`; the DAG inherits worker
environment variables (`append_env=True`) and supplies run parameters for the
pipeline image, tracking URI, DVC remote, thresholds, training mode, and GPU count.

The pinned requirements are `apache-airflow==2.10.5` and `kfp==2.12.1`.
Airflow recommends installing with its version/Python-specific constraints file;
the example below is for Python 3.11 and is external to this repository:

```bash
# Ubuntu 24.04 has no python3.11 package, so install it with uv
sudo snap install astral-uv --classic
uv venv --seed --python 3.11 .airflow-venv
source .airflow-venv/bin/activate
python -m pip install -r airflow/requirements.txt \
  --constraint https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.11.txt
python -m pip install -e ".[orchestration]"
```

Install this in the Airflow environment and mount/copy the repository at
`/opt/mlops`. Configure `KFP_ENDPOINT` and other required runtime settings through
the Airflow worker's approved environment/secret mechanism. Do not place
credentials in DAG parameters.

Verify discovery and trigger with approved parameter values:

```bash
airflow dags list
airflow dags trigger qwen_lora_lifecycle --conf '{
  "max_samples": 2000,
  "dataset_revision": "",
  "base_model_revision": "",
  "mlflow_tracking_uri": "https://<reachable-mlflow-endpoint>",
  "eval_min_token_f1": "<approved-value-between-0-and-1>",
  "eval_min_exact_match": "",
  "dvc_remote_url": "s3://<dvc-bucket>/dvc",
  "training_mode": "lora",
  "gpu_count": 1,
  "pipeline_image": "ghcr.io/<owner>/<repository>:<tag>"
}'
airflow dags list-runs -d qwen_lora_lifecycle
```

These are Airflow CLI invocations, not a tested local Airflow deployment. The
Airflow DAG itself has no repository unit test. Check Airflow task logs and the
KFP UI for the launched run and component-level failures.

## Serving

The `serving/Dockerfile` builds the FastAPI gateway image. The KServe runtime
manifest pins `vllm/vllm-openai:v0.8.5`. Local Compose does not start either
container. The KServe and gateway manifests contain image, repository, IRSA,
secret, and model URI placeholders that must be replaced or provisioned.

### Local vLLM and gateway

**Prerequisites:** merged model from training, Docker with NVIDIA GPU support for
the example command, vLLM image access, and installed Python package.

Start vLLM in one terminal:

```bash
MODEL_PATH="$(realpath artifacts/qwen-lora/merged)"
docker run --rm --gpus all -p 8000:8000 \
  --mount "type=bind,source=${MODEL_PATH},target=/mnt/models,readonly" \
  vllm/vllm-openai:v0.8.5 \
  --model /mnt/models --served-model-name qwen-instruct
```

`--gpus all` requires NVIDIA Container Toolkit/compatible Docker GPU support.
The repository does not document a validated CPU vLLM image command.

Start the gateway in another terminal:

```bash
export VLLM_BASE_URL="http://localhost:8000"
# Set a local-only token securely if you want to enforce authentication:
export GATEWAY_API_TOKEN="<local-development-token>"
python -m uvicorn ml_platform.gateway:app --host 127.0.0.1 --port 8080
```

When `GATEWAY_API_TOKEN` is unset, protected endpoints are not authenticated by
the application. Do not expose that configuration outside a trusted local test.
`VLLM_API_TOKEN` is optional and is sent only to the upstream when set.

### Test model and chat endpoints

The gateway proxies `GET /v1/models` and `POST /v1/chat/completions` to the
configured vLLM base URL. The gateway's health response is
`{"status":"ok"}`. Model/chat response contents depend on the running model.

```bash
curl -i http://127.0.0.1:8080/health
curl -i -H "Authorization: Bearer ${GATEWAY_API_TOKEN}" \
  http://127.0.0.1:8080/v1/models
curl -i -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer ${GATEWAY_API_TOKEN}" \
  -H "Content-Type: application/json" \
  --data '{"model":"qwen-instruct","messages":[{"role":"user","content":"Say hello."}],"stream":false}'
```

**Expected signal:** health returns HTTP 200 and JSON status `ok`; `/v1/models`
and chat responses are relayed from upstream. If the gateway cannot reach vLLM,
it returns 502. A non-200 upstream response is relayed with its status. The
gateway strips the caller's Authorization header and uses `VLLM_API_TOKEN` only
when configured.

Example request and response shapes (the model list and generated completion are
returned by the configured vLLM server; the placeholders below are not observed
responses):

```http
GET /v1/models
Authorization: Bearer <gateway-token>
```

```json
{
  "object": "list",
  "data": [
    {"id": "qwen-instruct", "object": "model", "owned_by": "<upstream-value>"}
  ]
}
```

```http
POST /v1/chat/completions
Authorization: Bearer <gateway-token>
Content-Type: application/json
```

```json
{
  "model": "qwen-instruct",
  "messages": [{"role": "user", "content": "Say hello."}],
  "stream": false
}
```

The upstream returns an OpenAI-compatible completion object; its ID, timestamps,
usage fields, finish reason, and generated text are runtime/model-dependent.
Setting `"stream": true` forwards server-sent-event chunks from upstream.

The feedback endpoint has this request/response shape:

```http
POST /quality/feedback
Authorization: Bearer <gateway-token>
Content-Type: application/json
```

```json
{
  "prediction": "The artifact is immutable.",
  "reference": "This artifact is immutable."
}
```

```json
{"exact_match": 0.0, "token_f1": 0.75}
```

It accepts non-empty strings, computes both scores, and updates aggregate
counters; it does not persist the submitted text. Protect it and treat references
as sensitive.

### Build gateway image

From the repository root:

```bash
docker build -t <registry>/<owner>/<repository>:<tag>-gateway -f serving/Dockerfile .
```

The image installs the base project dependencies and runs Uvicorn as a non-root
user on port 8080.
The root `Dockerfile` instead includes training, orchestration, and data extras
and is used by pipeline/rollback manifests. CI is configured to publish both
images only on tag pushes; no CI result is asserted here.

### KServe deployment and canary

**Prerequisites:** a running cluster with compatible KServe CRDs/runtime, vLLM
GPU support, S3 access through the `qwen-model-reader` service account, and a
promoted immutable model URI. None of those control planes is installed by the
repository.

1. Replace the model URI in `kubernetes/serving/kustomization.yaml` with the
   exact immutable `serving_storage_uri` recorded on the promoted MLflow version.
2. Replace the IRSA role ARN in
   `kubernetes/serving/model-reader-serviceaccount.yaml`.
3. Ensure namespace `ml-serving` and KServe CRDs exist.
4. Apply the Kustomize resources:

```bash
kubectl apply -k kubernetes/serving
kubectl get inferenceservice qwen-instruct -n ml-serving
kubectl get pods,services -n ml-serving
```

**Expected signal:** the InferenceService reaches Ready and the predictor pod is
running. These signals have not been observed in this documentation update.
Check `kubectl describe inferenceservice qwen-instruct -n ml-serving` and pod
events for scheduling, image, model download, and runtime failures.

Canary traffic is declared as zero initially. KServe's predictor
`canaryTrafficPercent` is the configured field. After a stable revision is
serving and reviewed, set a small approved percentage in
`kubernetes/serving/inferenceservice.yaml` and apply through your reviewed
GitOps flow. The provided rollback CronJob patches that percentage back to zero
when configured error-ratio or P95 thresholds are breached. It requires its
container image, Prometheus endpoint, KServe resource, and narrow RBAC to be
correct. It does not restore an old artifact URI by itself.

### Expose and test the cluster endpoint

The repository does not include an Ingress, LoadBalancer, DNS, or TLS manifest.
For a temporary, local test, forward the gateway Service (after gateway deployment):

```bash
kubectl port-forward -n ml-serving svc/inference-telemetry-gateway 8080:8080
```

In another terminal, run the same `/health`, `/v1/models`, and
`/v1/chat/completions` curl commands above against `http://127.0.0.1:8080`.
For an external endpoint, configure ingress/load balancing, TLS, DNS,
authentication, and network policy according to the cluster's chosen setup.

## Monitoring

### Local Prometheus and Grafana

**Purpose:** inspect gateway metrics locally.  
**Prerequisites:** Compose stack and gateway running on host port 8080.

```bash
docker compose up -d prometheus grafana
docker compose ps
```

Prometheus is configured to scrape `host.docker.internal:8080/metrics` every
15 seconds. Open Prometheus at `http://localhost:9090` and Grafana at
`http://localhost:3000`. Grafana credentials come from `.env` (defaults in
`.env.example` are development-only). The provisioned datasource/dashboard is
mounted from `monitoring/grafana/`.

The gateway exports request counts, request-duration histogram, approximate
prompt character sizes, feedback aggregates, and prompt-size PSI when configured.
The Compose Prometheus scrape configuration does not scrape GPU/DCGM metrics.

### Kubernetes Prometheus Operator and GPU metrics

`kubernetes/monitoring/servicemonitors.yaml` defines ServiceMonitor and
PrometheusRule resources; `dcgm-exporter.yaml` defines a DCGM DaemonSet, Service,
and ServiceMonitor. These require the Prometheus Operator CRDs and a monitoring
stack configured to select label `release: prometheus`. These manifests are not
Helm installation instructions.

After installing a compatible operator, creating the `monitoring` namespace, and
verifying GPU nodes/device access:

```bash
kubectl apply -f kubernetes/monitoring/dcgm-exporter.yaml
kubectl apply -f kubernetes/monitoring/servicemonitors.yaml
kubectl get pods,services -n monitoring
kubectl get servicemonitor,prometheusrule -A
```

The DCGM manifest exports GPU telemetry on port 9400. Its presence does not prove
GPU telemetry is being scraped; verify Prometheus targets and query available
DCGM metrics in the chosen monitoring stack. For a direct exporter inspection:

```bash
kubectl port-forward -n monitoring svc/dcgm-exporter 9400:9400
```

In another terminal, run `curl http://127.0.0.1:9400/metrics`.
Confirm the output contains GPU metrics from the deployed exporter version, then
query those observed metric names in Prometheus. No Grafana GPU dashboard is
provided.

### OpenTelemetry and latency/error monitoring

Set `OTEL_EXPORTER_OTLP_ENDPOINT` to the HTTP OTLP endpoint of an externally
available collector. The gateway only adds its batch span processor when this
setting is non-empty. No collector is included in Compose or Kubernetes manifests.

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT="http://<reachable-otlp-collector>:4318"
```

Restart the gateway after setting the variable. Verify spans in the selected
collector/backend; there is no collector UI or trace backend provisioned here.
The gateway metrics include:

- `ml_inference_requests_total` with method and success/error labels
- `ml_inference_request_duration_seconds`
- `ml_inference_prompt_characters`
- drift and aggregate feedback metrics

The repository's alert rules use an error ratio over 5% for 5 minutes, P95 latency
over 2 seconds for 10 minutes, and labeled feedback token-F1 below 0.5 with at
least 20 samples. These are example configured thresholds—not a declared SLO.

### Prompt-size drift

To enable PSI, set `DRIFT_REFERENCE_BINS` to ascending positive integer prompt-size
boundaries and `DRIFT_REFERENCE_COUNTS` to one non-negative count per bin plus
one, with a non-zero total. Example shapes (replace with observed training
baseline values):

```bash
export DRIFT_REFERENCE_BINS="<comma-separated-ascending-boundaries>"
export DRIFT_REFERENCE_COUNTS="<comma-separated-counts-one-longer-than-bins>"
```

The gateway computes PSI after at least 100 observed requests. This measures a
prompt-length proxy only; it is not semantic drift detection. Invalid configured
baselines fail gateway startup rather than silently disabling the metric.

### Quality feedback

`POST /quality/feedback` accepts non-empty `prediction` and `reference` strings
and returns exact match and token F1. It updates counters but does not persist
the strings. Protect the endpoint and treat submitted references as sensitive.

## AWS EKS deployment

> [!WARNING]
> Terraform creates billable AWS resources. Review region support, quotas, the
> generated plan, and current AWS pricing before applying. Kubernetes add-ons
> must be installed separately. No end-to-end EKS deployment is claimed.

### Configure credentials and Terraform

**Prerequisites:** AWS CLI, Terraform `>=1.7.0`, authorized AWS principal, a target
region with three available AZs, and permission to create the planned resources.

Configure a named AWS CLI profile interactively. Do not paste credentials into
the README, shell command, or Terraform variables:

```bash
aws configure --profile mlops-dev
aws sts get-caller-identity --profile mlops-dev
```

```bash
export AWS_PROFILE=mlops-dev
cp terraform/terraform.tfvars.example terraform/terraform.tfvars
cd terraform
terraform init
terraform fmt -check -recursive
terraform validate
terraform plan -out=dev.tfplan
terraform show dev.tfplan
```

The defaults in `terraform/variables.tf` are name `mlops-dev`, region
`us-west-2`, EKS Kubernetes version `1.34`, CPU type `m7i.large`, and no GPU
node group. Verify that the configured EKS version is currently supported in the
selected account/region before planning. The Terraform network module enables a
single NAT gateway and requires three AZs. The EKS API endpoint is configured
for both public and private access; restrict public access to approved CIDRs
before using this as anything beyond a reviewed development baseline.

### Optional GPU node group

To use the repo's commented example in `terraform/terraform.tfvars.example`, add
the following block to the local `terraform.tfvars` after confirming regional
availability, quota, and cost:

```hcl
gpu_node_groups = {
  gpu = {
    instance_types = ["g5.2xlarge"]
    min_size       = 0
    max_size       = 1
    desired_size   = 1
  }
}
```

The sample SKU is an example in the repository, not a guarantee of availability.
One GPU is sufficient for a single KFP training task or one KServe replica, but
not necessarily both concurrently. The NVIDIA device plugin/operator is not
installed by Terraform or these manifests; install a compatible upstream
component before expecting `nvidia.com/gpu` scheduling.

### Apply and connect to EKS

After reviewing the plan and confirming its account/region:

```bash
terraform apply dev.tfplan
terraform output
```

Capture outputs without committing them:

```bash
cluster="$(terraform output -raw cluster_name)"
dvc_bucket="$(terraform output -raw dvc_bucket_name)"
model_bucket="$(terraform output -raw model_bucket_name)"
dvc_role="$(terraform output -raw dvc_writer_role_arn)"
model_role="$(terraform output -raw model_reader_role_arn)"
region="us-west-2" # Match aws_region in terraform.tfvars.
aws eks update-kubeconfig --region "$region" --name "$cluster"
kubectl get nodes
cd ..
```

**Expected signal:** `kubectl get nodes` lists the EKS worker nodes as Ready.
If access fails, check AWS identity, EKS access policy/cluster access entries,
region, cluster name, and kubeconfig context.

### Install cluster prerequisites

Terraform does not install Kubeflow Pipelines, KServe, vLLM, Argo CD, Prometheus
Operator/Grafana, ingress, or the NVIDIA device plugin. The repository contains
Kubernetes manifests for selected application resources, not charts or versions
for these prerequisites. Choose mutually compatible upstream versions, follow
their official installation docs, and verify CRDs before applying this repo's
resources. No exact `helm install` commands can be sourced from this repository.

### Apply project resources

Before applying:

- Replace IRSA role ARN placeholders in
  `kubernetes/kubeflow/pipeline-serviceaccount.yaml` and
  `kubernetes/serving/model-reader-serviceaccount.yaml` using Terraform outputs.
- Replace the model storage URI in `kubernetes/serving/kustomization.yaml` with
  the immutable approved URI.
- Replace image references in gateway and rollback manifests with built images.
- Replace the Git repository URL in `kubernetes/argocd/application.yaml`.
- Create secrets through your approved secret manager; do not put values in Git.
- Confirm ingress and monitoring namespace labels match the NetworkPolicy.

Create namespaces and apply the DVC service account:

```bash
kubectl create namespace kubeflow --dry-run=client -o yaml | kubectl apply -f -
kubectl apply -f kubernetes/kubeflow/pipeline-serviceaccount.yaml
kubectl apply -k kubernetes/serving
```

`kubectl apply -k kubernetes/serving` includes `ml-serving`, model reader identity,
runtime, and InferenceService. It requires KServe CRDs and the updated immutable
URI/role ARN. Configure KFP runs to use service account `pipeline-runner` in
namespace `kubeflow`.

Create the gateway secret from a token file exported by your approved secret
manager. The following prompts for the file path; it does not print the token.
Then apply the gateway resources.

```bash
read -r -p "Path to protected token file: " secret_file
kubectl create secret generic inference-gateway-auth -n ml-serving --from-file="api-token=$secret_file"
kubectl apply -f kubernetes/monitoring/gateway-deployment.yaml
kubectl apply -f kubernetes/monitoring/gateway-networkpolicy.yaml
```

The backend token secret is optional in the manifest; create
`inference-backend-auth` only if you configure the backend token. Verify deployment:

```bash
kubectl get inferenceservice,pods,services -n ml-serving
kubectl describe inferenceservice qwen-instruct -n ml-serving
```

### Argo CD

Argo CD itself is an external prerequisite. After installing it, replace
`REPLACE_ORG/REPLACE_REPO` in `kubernetes/argocd/application.yaml`, commit/push
the serving configuration, then apply:

```bash
kubectl apply -f kubernetes/argocd/application.yaml
kubectl get application qwen-inference -n argocd
```

The manifest targets `main`, uses automated sync and self-heal, and sets
`prune: false`. Confirm Argo CD can read the repository and the serving path is
configured for the intended environment.

### Monitoring and rollback on EKS

After installing a Prometheus Operator compatible with `ServiceMonitor` and
`PrometheusRule`, check/update the Prometheus URL in the rollback manifest and
replace its image placeholder. Then:

```bash
kubectl apply -f kubernetes/monitoring/servicemonitors.yaml
kubectl apply -f kubernetes/monitoring/dcgm-exporter.yaml
kubectl apply -f kubernetes/monitoring/canary-rollback.yaml
kubectl get servicemonitor,prometheusrule -A
kubectl get cronjob qwen-canary-safety-check -n ml-serving
```

Do not install the rollback CronJob until gateway metrics exist, Prometheus is
reachable from the job, KServe CRDs exist, and its service account can patch only
the target InferenceService. Missing Prometheus results intentionally cause a
failed check, not an assumed healthy canary.

### Test the EKS endpoint

The repo has no ingress/load-balancer or TLS resource. Start a temporary
port-forward after the gateway Service is ready:

```bash
kubectl port-forward -n ml-serving svc/inference-telemetry-gateway 8080:8080
```

Then use the local API tests under [Serving](#serving). For a real endpoint,
provision ingress/load-balancing, DNS, TLS, and authentication separately.

## Benchmark methodology and result templates

No measured benchmark results are stored in the repository.

### Model quality benchmark

1. Freeze and record dataset and base-model revisions; retain the test SHA-256.
2. Keep the held-out test split out of threshold tuning.
3. Run greedy generation with `max_new_tokens=256` unless the run explicitly records another setting.
4. Record sample count, exact match, normalized token F1, and mean generation seconds.
5. Record hardware, CUDA/PyTorch/Transformers versions, seed, thresholds, and MLflow run ID.
6. Compare base model and adapter only after implementing a baseline path that uses identical prompts and decoding. The present evaluator requires an adapter.
7. Preserve the JSON report and MLflow gate status. A passing test suite is not a model benchmark.

| Field | Observed value |
|---|---|
| Run ID / model revision | `<value>` |
| Dataset revision / test SHA-256 | `<value>` |
| Samples | `<value>` |
| Exact match / threshold | `<value>` |
| Token F1 / threshold | `<value>` |
| Mean generation seconds | `<value>` |
| Hardware/software | `<value>` |
| Gate status | `<passed / failed / not run>` |

Exact match and token F1 are token-normalized metrics, not human preference or an
LLM-as-judge score.

### Inference performance benchmark

Pin the merged model URI, vLLM image, GPU SKU/count, context limit, gateway image,
request token lengths, and concurrency. Warm the model; measure low/expected/peak
concurrency and sustained traffic. Capture time-to-first-token, inter-token and
end-to-end P50/P95/P99, request error rate, RPS, input/output tokens per second,
GPU utilization/memory, and model cold-start duration. Use a load generator for
per-request distributions; Prometheus histogram metrics alone do not measure
TTFT/inter-token timings. Define SLOs separately and label runs, not assumptions.

| Field | Observed value |
|---|---|
| Model URI / runtime image / GPU | `<value>` |
| Prompt and output token ranges | `<value>` |
| Warm-up / duration / concurrency | `<value>` |
| End-to-end P50/P95/P99 | `<value>` |
| TTFT / inter-token P50/P95/P99 | `<value>` |
| RPS / tokens per second / errors | `<value>` |
| GPU utilization / memory / cold start | `<value>` |

## GPU resources and cost

The KServe manifests request one GPU, 4–8 CPU, and 16–32 GiB memory. The KFP
task requests 4 CPU, 24 GiB memory, and one or more GPUs (`GPU_COUNT`).
Terraform's default has only CPU nodes and an empty GPU node group. GPU SKU,
availability, utilization, EBS, networking, storage, and region pricing are
environment-dependent; there is no repository-verified cost estimate.

Measure actual spend for the same billing period across:

| Cost category | Capture / estimate basis |
|---|---|
| EKS | Control-plane hours plus CPU/GPU worker instance-hours |
| Networking | Single NAT gateway hours/data, load balancers, cross-AZ and public transfer |
| Storage | EBS volume/IOPS, S3 GB-month and request count, model artifact transfer |
| Registry/observability | Image storage/transfer, logs, metrics storage and ingestion |
| Training | GPU/CPU hours, data transfer, storage, and idle time per run |
| Serving | GPU uptime, replicas, supporting CPU/memory, and model load/idle time |

Set desired GPU capacity to zero while idle where operationally safe, define S3
retention without deleting rollback artifacts prematurely, and use AWS budgets.
The Terraform modules set S3 public-access blocks, SSE-KMS, versioning, and
separate IRSA identities; confirm the key policies and access model in your
account.

## Failure injection and disaster recovery

These are proposed validation scenarios, not tests already performed.

| Failure | Expected behavior | Check |
|---|---|---|
| vLLM is unreachable | Gateway returns 502 and records an error | Gateway logs and Prometheus |
| Oversized gateway body | HTTP 413 at configured body limit | Client status and absence of upstream request |
| Missing bearer token | HTTP 401 on `/v1/*` and feedback when token is set | Client response |
| Invalid drift configuration | Gateway startup fails with baseline validation error | Pod/process logs |
| Evaluation below gate | Non-zero exit; promotion denied | `evaluation.json`, MLflow gate tag |
| Run/test digest mismatch | Promotion refuses publication/alias | Error and unchanged registry alias |
| S3 versioning disabled | Artifact publisher rejects target bucket | Promotion logs |
| Canary exceeds thresholds | CronJob patches canary percent to zero | Job logs and InferenceService spec |
| Prometheus unavailable | Rollback query fails, not treated as healthy | Failed CronJob |
| GPU node unavailable | KFP/KServe pods remain unscheduled | Pod events and node capacity |
| S3/IAM denied | DVC or model loading fails | Pod events, CloudTrail/IAM policy review |

For recovery, retain immutable promoted artifacts and the preceding serving URI,
restore MLflow metadata and object storage from independently configured backups,
restore Terraform-managed infrastructure from reviewed state, and redeploy the
last known-good URI. The repository does not define backup automation, RPO/RTO,
retention, or a complete automatic model rollback.

## Security and limitations

- The gateway optionally uses a shared bearer token; if unset, it does not require
  authentication for protected routes.
- K8s gateway deployment references Kubernetes secrets. Use a secret manager and
  encryption-at-rest controls; never commit secret values.
- Gateway strips incoming Authorization and optionally injects `VLLM_API_TOKEN`.
- Default body size is 1 MiB. Prompt/completion text is not logged by the gateway;
  approximate prompt length and aggregate feedback counters are exposed.
- Gateway container runs non-root, read-only root filesystem, no privilege
  escalation, and drops Linux capabilities.
- Terraform creates IRSA roles for DVC writer and model reader, and private,
  versioned SSE-KMS buckets. Model reader policy is read-only.
- The application has no built-in TLS termination, OIDC/user authorization,
  tenant isolation, rate limiting, quotas, content filtering, prompt-injection
  defense, or secrets rotation.
- Feedback accepts potentially sensitive text and has no retention/deletion API.
- Upstream vLLM may log prompts; review its logging and access policy separately.
- PSI measures approximate prompt character-count drift, not semantic drift.
- Compose MLflow uses local SQLite and MinIO; it is not a highly available server.
- KServe, KFP, Argo CD, GPU device plugin, ingress, Prometheus Operator, and OTLP
  collector installation are external and unvalidated by these files.
- Review Qwen license, dataset license/terms, model safety, and company policy.

## Troubleshooting

| Symptom | Likely checks and action |
|---|---|
| CUDA unavailable | Check `python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"`, driver, container GPU support, and matching PyTorch wheel. CUDA is not pinned in this repo. |
| GPU out-of-memory | Reduce `--max-length`, batch size or sample size; inspect GPU memory. QLoRA uses 4-bit weights but still requires runtime/KV memory. |
| Docker build failure | Confirm Docker daemon, repo root as build context, Dockerfile path, network/package registry, and Python dependency resolution. |
| MLflow connection/artifact failure | Check `MLFLOW_TRACKING_URI`, Compose health, MinIO bucket init, `MLFLOW_S3_ENDPOINT_URL`, and process AWS credentials. |
| DVC authentication/endpoint failure | Check `dvc remote list`, local endpoint override, MinIO health/bucket and AWS-compatible credentials. |
| KFP run fails before start | Validate `KFP_ENDPOINT`, published image, pipeline package, thresholds, DVC/MLflow URLs, and service account. |
| KFP pod pending | GPU count, node labels/device plugin, 4 CPU/24 GiB requests, namespace quota, image pull permissions. |
| KServe not Ready | Validate KServe CRDs/runtime, immutable model URI, IRSA, S3/KMS access, GPU capacity, image compatibility, and model context settings. |
| Kubernetes scheduling failure | Inspect `kubectl describe pod`, node allocatable resources, PVCs/taints, GPU plugin, and resource quotas. |
| AWS access denied | Run `aws sts get-caller-identity`; verify profile, EKS access, Terraform IAM permissions, IRSA subject/role ARN, S3 bucket policy, and KMS encryption context. |
| Gateway returns 401 | Provide correct `GATEWAY_API_TOKEN`; confirm secret key `api-token` and deployment rollout. |
| Gateway returns 502 | Check `VLLM_BASE_URL`, predictor service, vLLM readiness, backend token, and network policy. |
| PSI metric unavailable | Supply valid ascending bins and one-more counts; wait for 100 requests. It is prompt length, not semantic drift. |
| No Grafana metrics | Check gateway `/metrics`, Prometheus target, `host.docker.internal` resolution, ServiceMonitor selection labels, and operator CRDs. |
| Canary rollback fails | Inspect CronJob logs, Prometheus query/service, image, KServe CRD, and narrow Role/RoleBinding. |

## FAQ

**Does this README document a successful model run or deployment?**  
No. It documents commands and expected verification signals; no successful model,
benchmark, cloud, or cluster result is asserted.

**Can I compare the base model and fine-tuned model with the provided evaluator?**  
Not directly. The evaluator requires an adapter and does not implement a base-only
or paired comparison mode.

**Does `terraform apply` install KServe, KFP, Argo CD, or Prometheus?**  
No. Terraform creates the infrastructure represented by its modules. Cluster
add-ons are separate prerequisites.

**Does the rollback CronJob restore the previous model artifact?**  
No. It sets canary traffic to zero. Restoring an older immutable `storageUri`
requires an explicit serving configuration change.

**Are the AWS costs known?**  
No. The repository has no verified estimate; actual cost depends on region, GPU
SKU, capacity, network use, and retention.

## Screenshots

No screenshots are included because no environment evidence is provided. Add only
captured and reviewed images; redact credentials, account/tenant identifiers,
private bucket names, and customer data.

| Surface | Placeholder |
|---|---|
| MLflow run | Screenshot placeholder — add verified, redacted capture |
| Grafana dashboard | Screenshot placeholder — add verified, redacted capture |
| KServe status | Screenshot placeholder — add verified, redacted capture |
| Kubeflow run | Screenshot placeholder — add verified, redacted capture |

## Validation and implementation status

The commands in this README were checked against files and configuration present
in the repository. **They were not executed as part of this documentation edit.**
“Test-covered” means a corresponding test file exists; it does not claim that a
test run passed in this session. CI is configured to run Ruff and pytest on
Ubuntu/Python 3.11, but no live CI run is asserted here.

### Validation categories

- **Commands executed for this README:** none. No installation, model, container,
  cloud, or cluster result is claimed.
- **Existing unit-test coverage:** `tests/test_data.py`, `test_sft.py`,
  `test_quality.py`, `test_drift.py`, `test_gateway.py`, `test_artifacts.py`,
  `test_config.py`, and `test_pipeline.py` cover focused library behavior. Run
  `pytest` to execute them in your environment.
- **Not executed here:** Python/DVC installation, Docker Compose, dataset/model
  downloads, LoRA/QLoRA training, evaluation/promotion against MLflow/S3, KFP or
  Airflow runs, EKS provisioning, Helm/upstream add-on installs, KServe/vLLM
  serving, monitoring, and rollback.
- **Planned/not shipped:** base-model comparison mode, inference load-test suite,
  cluster bootstrap/Helm releases, and backup/restore automation.

| Capability | Repository status | Test/validation boundary |
|---|---|---|
| Data normalization and deterministic split | Implemented | Covered by `tests/test_data.py`; dataset download not run here |
| Assistant-only SFT token masks | Implemented | Covered by `tests/test_sft.py`; no training run claimed |
| LoRA training and MLflow logging | Implemented | No full model training test or observed MLflow run |
| QLoRA | Implemented, CUDA-dependent | No CUDA/`bitsandbytes` end-to-end validation |
| Evaluation and quality gates | Implemented | Metric/gate unit tests; no benchmark result |
| Model registration and promotion | Implemented | Artifact-publication unit tests; no promotion-command test or live S3 publish |
| Local Compose stack | Configuration present | No containers started/verified here |
| KFP pipeline definition and launcher | Implemented | Local sequential pipeline has a unit test; KFP compile/submit and cluster execution not tested |
| Airflow launcher DAG | Implemented | No Airflow deployment or DAG test |
| Gateway health/auth/proxy/streaming | Implemented | Gateway unit tests; no external load/production test |
| Prometheus/Grafana and DCGM resources | Configuration present | No live scrape/operator installation |
| KServe/vLLM deployment | Manifests present | No live KServe/GPU deployment |
| Canary rollback | Code and manifest present | No live Prometheus/Kubernetes rollback test |
| Terraform EKS/S3/IRSA | Modules present | No apply/plan result or cost validation |
| Helm install instructions for cluster add-ons | Not included | Select/version upstream dependencies separately |
| Base-model comparison mode | Not implemented | Current evaluator requires an adapter |
| Inference load-test suite | Not included | Use methodology above; report observed output |
| Backup/restore automation | Not included | Define and test environment-specific DR |

## Cleanup

### Stop local services

Stop containers while preserving named volumes:

```bash
docker compose down
```

To remove local MinIO, MLflow, Prometheus, and Grafana data volumes as well:

```bash
docker compose down --volumes
```

This second command is destructive to local state; use only when you intend to
delete those datasets, artifacts, and monitoring history.

### Destroy AWS resources

Before destroying, review model/DVC bucket contents, MLflow backups, and Terraform
state. S3 buckets use `force_destroy = false`; Terraform destroy will not empty
them automatically and may fail until objects are handled under your retention
policy. Do not remove the only copy of model artifacts or state.

From `terraform/`, after reviewing the target account and plan:

```bash
terraform plan -destroy -out=destroy.tfplan
terraform show destroy.tfplan
terraform apply destroy.tfplan
```

This deletes billable infrastructure if the plan is applied. Retain or securely
remove local Terraform state and generated plans according to your organization's
policy; they may contain sensitive infrastructure metadata.

## Related documentation

- [Deployment guide](documentation/deployment.md)
- [Training and evaluation](documentation/training-evaluation.md)
- [Cost considerations](documentation/costs.md)
- [Troubleshooting](documentation/troubleshooting.md)
- [Kubernetes resources](kubernetes/README.md)
- [Terraform resources](terraform/README.md)
- [CI/CD](ci-cd/README.md)

Review model and dataset license terms before download, training, redistribution,
or serving.