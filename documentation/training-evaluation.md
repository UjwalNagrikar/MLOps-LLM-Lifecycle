# Reproducible training and evaluation

## Dataset versioning

The dataset CLI stores normalized `train.jsonl`, `validation.jsonl`, and `test.jsonl` files plus a `dataset-info.json` manifest with dataset identifier, requested revision, split fractions/counts, and seed. Supply `--revision` for a pinned upstream dataset revision; the default is explicitly recorded as `unresolved-default`. Pin the base model with `--base-model-revision` as well for reproducible reruns. DVC content hashes version the exact downloaded files. The pipeline logs both the generated `.dvc` pointer and dataset manifest to MLflow so the DVC object can be retrieved by the tracked run. DVC stores objects in `s3://mlops-data/dvc` locally or the Terraform DVC bucket in AWS. Use DVC's standard AWS credential chain for private buckets.

## Fine-tuning

Default training uses LoRA on Qwen attention and MLP projections. `--qlora` selects 4-bit NF4 loading and requires NVIDIA CUDA and `bitsandbytes`; it fails rather than silently falling back to CPU. Training masks user/system tokens from the loss and supervises assistant tokens only. Validation loss selects the best checkpoint. The test set is not used by the Trainer. The output contains adapter weights and a merged full model suitable for vLLM. Merging QLoRA requires enough memory to load the base weights in the selected precision. Keep artifacts immutable and identify them by MLflow run/version.

The CPU path uses float32 for compatibility and supports development/smoke runs, but may be slow or memory constrained for the 1.5B base model. The trainer masks all non-assistant tokens and supervises assistant spans only. Review truncation rates and task-specific loss masking before scaling.

## Evaluation and promotion

Evaluation runs greedy generation against the held-out test JSONL and computes lexical exact match and token F1. Choose acceptance thresholds from task requirements rather than adopting example values. Supply `--run-id` to attach metrics and the evaluation report to the MLflow training run. Promotion cross-checks the report against MLflow metrics, downloads that version's merged artifact, publishes it to a content-addressed S3 prefix, records the serving URI and artifact digest on the model version, and only then sets the `production` alias. Supply `--s3-prefix s3://<private-model-bucket>/<release-prefix>` to promotion. Store the evaluation JSON with the release record. Never use the final held-out set repeatedly for hyperparameter tuning.

No sample performance metric is included in this repository because no training run has been executed.
