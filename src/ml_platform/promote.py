"""Promote an evaluated MLflow model version to the production alias."""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from ml_platform.artifacts import publish_model_directory
from ml_platform.config import Settings
from ml_platform.quality import check_quality_gates

LOGGER = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--version")
    parser.add_argument("--run-id")
    parser.add_argument("--evaluation-json", required=True)
    parser.add_argument("--s3-prefix", required=True)
    parser.add_argument("--tracking-uri", default=None)
    args = parser.parse_args()

    settings = Settings.from_env()
    tracking_uri = args.tracking_uri or settings.mlflow_tracking_uri
    if not tracking_uri:
        parser.error("--tracking-uri or MLFLOW_TRACKING_URI is required")
    if not args.version and not args.run_id:
        parser.error("provide --version or --run-id to identify a registered model version")
    with open(args.evaluation_json, encoding="utf-8") as handle:
        evaluation = json.load(handle)
    metrics = evaluation.get("metrics", evaluation)
    check_quality_gates(
        metrics,
        settings.eval_min_token_f1,
        settings.eval_min_exact_match,
    )
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    if args.version:
        version = args.version
    else:
        versions = client.search_model_versions(f"name='{args.model_name}'")
        matching = [item for item in versions if item.run_id == args.run_id]
        if not matching:
            raise ValueError(f"no registered version found for MLflow run {args.run_id}")
        version = max(matching, key=lambda item: int(item.version)).version
    model_version = client.get_model_version(args.model_name, version)
    evaluation_run_id = evaluation.get("run_id")
    if not evaluation_run_id:
        raise ValueError("evaluation report must identify its MLflow run_id")
    if model_version.run_id != evaluation_run_id:
        raise ValueError("evaluation report run_id does not match the selected registered version")
    run = client.get_run(model_version.run_id)
    if run.data.tags.get("evaluation_gate_status") != "passed":
        raise ValueError("MLflow run does not record a passing evaluation quality gate")
    run_params = run.data.params
    expected_base_model = run_params.get("base_model")
    expected_revision = run_params.get("base_model_revision", "unresolved-default")
    if evaluation.get("base_model") != expected_base_model:
        raise ValueError("evaluation base_model does not match the model training run")
    if evaluation.get("base_model_revision") != expected_revision:
        raise ValueError("evaluation base_model_revision does not match the model training run")
    test_digest = evaluation.get("test_sha256")
    if (
        not test_digest
        or run.data.tags.get("evaluation_test_sha256") != test_digest
    ):
        raise ValueError("evaluation test-set digest is missing or does not match the MLflow run")
    recorded_f1 = run.data.metrics.get("token_f1")
    recorded_exact = run.data.metrics.get("exact_match")
    recorded_count = run.data.metrics.get("sample_count")
    if recorded_f1 is None or recorded_exact is None or recorded_count is None:
        raise ValueError("MLflow run does not contain observed evaluation metrics; refusing promotion")
    if not isinstance(metrics.get("token_f1"), (int, float)) or not isinstance(
        metrics.get("exact_match"), (int, float)
    ):
        raise ValueError("evaluation report must contain observed token_f1 and exact_match metrics")
    if abs(recorded_f1 - metrics.get("token_f1", float("nan"))) > 1e-8:
        raise ValueError("evaluation report token_f1 does not match the observed MLflow run metric")
    if abs(recorded_exact - metrics.get("exact_match", float("nan"))) > 1e-8:
        raise ValueError("evaluation report exact_match does not match the observed MLflow run metric")
    if recorded_count != metrics.get("sample_count"):
        raise ValueError("evaluation report sample_count does not match the observed MLflow run metric")
    check_quality_gates(
        {
            "sample_count": recorded_count,
            "token_f1": recorded_f1,
            "exact_match": recorded_exact,
        },
        settings.eval_min_token_f1,
        settings.eval_min_exact_match,
    )
    with tempfile.TemporaryDirectory(prefix="mlops-approved-model-") as download_dir:
        merged_model_dir = client.download_artifacts(
            model_version.run_id, "merged", dst_path=download_dir
        )
        storage_uri, content_digest = publish_model_directory(
            model_dir=Path(merged_model_dir),
            s3_prefix=args.s3_prefix,
            model_name=args.model_name,
            model_version=str(version),
        )
    client.set_model_version_tag(args.model_name, version, "serving_storage_uri", storage_uri)
    client.set_model_version_tag(args.model_name, version, "artifact_sha256", content_digest)
    client.set_registered_model_alias(args.model_name, "production", version)
    LOGGER.info(
        "Promoted %s version %s to production alias with serving URI %s",
        args.model_name,
        version,
        storage_uri,
    )


if __name__ == "__main__":
    main()
