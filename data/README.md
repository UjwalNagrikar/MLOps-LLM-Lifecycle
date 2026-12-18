# Data

The preparation module writes validated `train.jsonl`, `validation.jsonl`, and `test.jsonl` files under `data/processed/`. Each record contains `messages`, an ordered sequence of non-empty `user`/`assistant` messages. DVC tracks generated files; raw data and processed data are intentionally ignored by Git.

The default DVC remote is `s3://mlops-data/dvc`. For local MinIO, configure the endpoint in ignored `.dvc/config.local` and credentials through environment variables. The Kubeflow pipeline receives the Terraform bucket URL via `DVC_REMOTE_URL`; its container initializes DVC in no-SCM mode and pushes the generated dataset to that remote. Do not commit credentials.
