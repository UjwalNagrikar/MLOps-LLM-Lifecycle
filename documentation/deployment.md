# Deployment guide

## Local Compose

Copy `.env.example` to `.env`, use non-default local passwords, then run `docker compose up -d minio minio-init mlflow`. Add Prometheus/Grafana with `docker compose up -d`. Start the gateway locally with `uvicorn ml_platform.gateway:app --port 8080` after setting `VLLM_BASE_URL`; install a compatible vLLM separately. Training and dataset libraries are installed with `pip install -e ".[dev,training,data]"`. For GPUs, install a PyTorch build compatible with the host's NVIDIA driver before training.

To run the Airflow DAG, install pinned Airflow/KFP dependencies from `airflow/requirements.txt` with the official Airflow constraints file for the chosen Python version. Install this package with `.[orchestration]`, mount the repository at `/opt/mlops`, and configure Airflow's KFP endpoint. Set `mlflow_tracking_uri`, `dvc_remote_url`, pipeline image, and at least one approved evaluation threshold in the Airflow run parameters; the launcher rejects missing tracking/storage/threshold values. Mount MLflow authentication/CA material as secrets rather than passing credentials in parameters. The KFP pod runs as `pipeline-runner` and uses IRSA for DVC object access.

## AWS EKS

1. Copy `terraform/terraform.tfvars.example` to `terraform/terraform.tfvars`, edit environment values, then initialize and apply `terraform/` in a reviewed plan. Commit Terraform's generated provider lock file. Configure the EKS client with `aws eks update-kubeconfig`.
2. Install the NVIDIA device plugin/GPU operator if using GPUs, a supported KServe release and runtime prerequisites, Prometheus/Grafana, Argo CD, and Kubeflow Pipelines. Apply `kubernetes/kubeflow/pipeline-serviceaccount.yaml` after replacing its annotation with Terraform's `dvc_writer_role_arn`, and configure pipeline runs to use that service account. Replace the model reader service-account role annotation with Terraform's `model_reader_role_arn`.
3. Build and publish the platform image to a private registry, set `MLOPS_PIPELINE_IMAGE` to its exact digest/tag before compiling the KFP package, update the gateway/rollback image tags, and update the Argo CD repository URL.
4. Run `python -m ml_platform.promote` with the passed quality gates and a `--s3-prefix` in the private versioned model bucket. Promotion publishes the exact registered merged model content-addressed to S3 and then assigns the MLflow production alias; the caller must have narrowly scoped model-bucket write permission.
5. Set the version's recorded `serving_storage_uri` in `kubernetes/serving/kustomization.yaml` through a reviewed GitOps change. Apply/sync the Kustomize application, verify readiness, smoke-test the OpenAI-compatible endpoint, and begin the canary at a small non-zero percentage.
6. Create the Kubernetes secrets `inference-gateway-auth` and (if vLLM backend authentication is enabled) `inference-backend-auth`; do not commit their values. Apply `kubernetes/monitoring/gateway-networkpolicy.yaml` after confirming namespace selectors. Observe Prometheus and Grafana. Install the optional `kubernetes/monitoring/canary-rollback.yaml` after verifying Prometheus service DNS and granting the narrow included RBAC.
7. Keep the prior immutable model URI and MLflow version available for rollback. The rollback job returns canary traffic to the stable KServe revision on error/latency breach; it is not a substitute for canary-specific metrics or human release approval.

Manifest schemas and runtime conventions can vary by KServe version. Validate the installed CRDs, model storage format, authentication, and vLLM GPU compatibility in staging before production.
