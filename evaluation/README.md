# Evaluation and model quality gates

`python -m ml_platform.evaluation` performs deterministic greedy generation on every validated record in the supplied test JSONL and writes the observed sample count, exact match, token F1, mean generation seconds, base model, revision, and MLflow run reference to the requested JSON output. Keep this final test split separate from the validation split used for checkpoint selection. It does not impose a universal score or fabricate a score.

Production promotion requires at least one explicit minimum threshold: `EVAL_MIN_TOKEN_F1` and/or `EVAL_MIN_EXACT_MATCH`. Set project-approved thresholds in deployment automation. A missing metric or absent thresholds fail closed. For an MLflow run, pass `--run-id` so observed values and the evaluation report are stored with that run. Then use `python -m ml_platform.promote --model-name ... --version ... --evaluation-json ... --s3-prefix s3://<bucket>/<prefix>` to verify recorded metrics, publish the exact registered merged model content-addressed to S3, and assign the `production` alias. Use a new registered version for each training run.

This baseline includes lexical metrics only; define task-specific safety, factuality, and human review before production use.
