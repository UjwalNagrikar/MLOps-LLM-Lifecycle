"""Held-out generation evaluation and MLflow quality-gate assignment."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from pathlib import Path

import mlflow
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from ml_platform.data import validate_jsonl
from ml_platform.config import Settings
from ml_platform.quality import check_quality_gates, score_generation

LOGGER = logging.getLogger(__name__)


def evaluate(
    base_model: str,
    adapter: Path,
    test_path: Path,
    max_new_tokens: int,
    base_model_revision: str | None,
) -> dict[str, float]:
    validate_jsonl(test_path)
    with test_path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=base_model_revision)
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        revision=base_model_revision,
        torch_dtype="auto" if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model = PeftModel.from_pretrained(base, adapter)
    model.eval()
    device = next(model.parameters()).device
    exact_scores: list[float] = []
    f1_scores: list[float] = []
    durations: list[float] = []
    for row in rows:
        messages = row["messages"]
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        start = time.perf_counter()
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        durations.append(time.perf_counter() - start)
        completion = tokenizer.decode(generated[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        exact, f1 = score_generation(completion, messages[-1]["content"])
        exact_scores.append(exact)
        f1_scores.append(f1)

    count = len(rows)
    return {
        "sample_count": float(count),
        "exact_match": sum(exact_scores) / count,
        "token_f1": sum(f1_scores) / count,
        "mean_generation_seconds": sum(durations) / count,
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--base-model-revision")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation.json"))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    metrics = evaluate(
        args.base_model,
        args.adapter,
        args.test,
        args.max_new_tokens,
        args.base_model_revision,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "metrics": metrics,
        "run_id": args.run_id,
        "base_model": args.base_model,
        "base_model_revision": args.base_model_revision or "unresolved-default",
        "test_dataset": str(args.test),
        "test_sha256": file_sha256(args.test),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    LOGGER.info("Observed evaluation metrics: %s", json.dumps(metrics, sort_keys=True))

    settings = Settings.from_env()
    gate_error = None
    try:
        check_quality_gates(
            metrics,
            settings.eval_min_token_f1,
            settings.eval_min_exact_match,
        )
    except ValueError as error:
        gate_error = str(error)

    if args.run_id:
        tracking_uri = args.tracking_uri or Settings.from_env().mlflow_tracking_uri
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        with mlflow.start_run(run_id=args.run_id):
            mlflow.log_metrics(metrics)
            mlflow.log_artifact(str(args.output), artifact_path="evaluation")
            mlflow.set_tag("evaluation_test_sha256", result["test_sha256"])
            mlflow.set_tag(
                "evaluation_gate_status", "failed" if gate_error else "passed"
            )
            if gate_error:
                mlflow.set_tag("evaluation_gate_error", gate_error)
    if gate_error:
        LOGGER.error("Model not eligible for promotion: %s", gate_error)
        raise SystemExit(1)
    LOGGER.info("Configured quality gates passed; evaluation artifact: %s", args.output)


if __name__ == "__main__":
    main()
