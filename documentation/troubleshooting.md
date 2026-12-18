# Troubleshooting

| Symptom | Checks |
|---|---|
| DVC cannot connect to MinIO | Confirm `docker compose ps`, endpoint `http://localhost:9000`, local DVC endpoint setting, bucket existence, and exported MinIO AWS credential variables. |
| MLflow artifact upload fails | Check MLflow container logs, bucket initialization, `MLFLOW_S3_ENDPOINT_URL`, and whether the client uses the same MinIO credentials. |
| Hugging Face dataset load fails | Verify the dataset name/split, network access, and dataset license; use `--dataset` and `--split` for a supported source. |
| CPU training runs out of memory | Reduce `--max-length`, use a smaller dataset and batch size, or run on a supported GPU. QLoRA specifically requires CUDA. |
| Model is registered but promotion is refused | Attach the observed evaluation with `--run-id`, set explicit project thresholds, verify the registered version refers to the same training run, and inspect evaluation JSON. |
| vLLM model fails to load | Confirm the S3 path contains merged model weights/tokenizer, IAM access, GPU capacity, compatible vLLM version, and context-length settings. |
| No PSI metric appears | Configure valid comma-separated reference bins/counts, then wait for at least 100 gateway requests. PSI is a prompt-length proxy. |
| Canary rollback job fails | Inspect CronJob logs, Prometheus URL/query availability, KServe CRD/version, and Role permissions. Missing Prometheus data intentionally produces a failed job rather than assuming health. |
| Grafana shows no gateway metrics | Start the gateway on port 8080, check Prometheus target status, and verify `host.docker.internal` resolution on the Docker host. |

Use structured logs and avoid adding prompts, completions, credentials, or raw request bodies to diagnostic logs.
