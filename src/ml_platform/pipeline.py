"""Local sequential orchestration entry point used by Airflow and CI."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys

from ml_platform.config import Settings

LOGGER = logging.getLogger(__name__)


def run_step(command: list[str], env: dict[str, str] | None = None) -> None:
    LOGGER.info("Running pipeline step: %s", " ".join(command))
    subprocess.run(command, check=True, env=env)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--dataset-revision")
    parser.add_argument("--dvc-remote-url")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--base-model-revision")
    parser.add_argument("--output-dir", default="artifacts/qwen-lora")
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--training-mode", choices=("lora", "qlora"), default="lora")
    parser.add_argument("--version-data", action="store_true")
    parser.add_argument("--evaluate-after-training", action="store_true")
    parser.add_argument("--require-mlflow", action="store_true")
    args = parser.parse_args()
    env = os.environ.copy()
    if args.require_mlflow and not Settings.from_env().mlflow_tracking_uri:
        raise RuntimeError("MLFLOW_TRACKING_URI is required for this orchestrated run")
    data_command = [
        sys.executable,
        "-m",
        "ml_platform.data",
        "--max-samples",
        str(args.max_samples),
    ]
    if args.dataset_revision:
        data_command.extend(["--revision", args.dataset_revision])
    run_step(data_command, env)
    if args.version_data:
        dvc_remote_url = args.dvc_remote_url or os.getenv("DVC_REMOTE_URL")
        if not dvc_remote_url:
            raise RuntimeError("DVC_REMOTE_URL is required when --version-data is enabled")
        run_step(["dvc", "remote", "modify", "storage", "url", dvc_remote_url], env)
        run_step(["dvc", "add", "data/processed"], env)
        run_step(["dvc", "push"], env)
    training_command = [
        sys.executable,
        "-m",
        "ml_platform.training",
        "--train",
        "data/processed/train.jsonl",
        "--validation",
        "data/processed/validation.jsonl",
        "--base-model",
        args.base_model,
        "--output-dir",
        args.output_dir,
    ]
    if args.qlora or args.training_mode == "qlora":
        training_command.append("--qlora")
    if args.base_model_revision:
        training_command.extend(["--base-model-revision", args.base_model_revision])
    if args.version_data:
        training_command.extend(["--dvc-pointer", "data/processed.dvc"])
    run_step(training_command, env)
    if args.evaluate_after_training:
        run_info_path = os.path.join(args.output_dir, "run-info.json")
        with open(run_info_path, encoding="utf-8") as handle:
            run_id = json.load(handle)["run_id"]
        run_step(
            [
                sys.executable,
                "-m",
                "ml_platform.evaluation",
                "--adapter",
                os.path.join(args.output_dir, "adapter"),
                "--base-model",
                args.base_model,
                "--test",
                "data/processed/test.jsonl",
                "--output",
                os.path.join(args.output_dir, "evaluation.json"),
                "--run-id",
                run_id,
            ]
            + (
                ["--base-model-revision", args.base_model_revision]
                if args.base_model_revision
                else []
            ),
            env,
        )


if __name__ == "__main__":
    main()
