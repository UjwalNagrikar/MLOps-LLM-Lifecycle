# MLflow

The Compose service uses a local SQLite backend and proxied artifacts in MinIO's `mlflow` bucket. This is for development only; use a managed database, private object storage, TLS, authentication/authorization, backups, and access controls in production. MLflow run metrics and registered model versions originate from actual training/evaluation executions.
