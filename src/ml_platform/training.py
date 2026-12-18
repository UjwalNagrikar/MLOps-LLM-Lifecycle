"""LoRA/QLoRA fine-tuning entry point with MLflow tracking and registration."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import mlflow
import torch
from datasets import Dataset
from mlflow.transformers import log_model
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    pipeline,
)

from ml_platform.config import Settings
from ml_platform.data import validate_jsonl
from ml_platform.sft import tokenize_assistant_only

LOGGER = logging.getLogger(__name__)


def _load_rows(path: Path) -> list[dict[str, object]]:
    validate_jsonl(path)
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


class AssistantOnlyCollator:
    def __init__(self, tokenizer: Any) -> None:
        self.tokenizer = tokenizer

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        token_features = [
            {"input_ids": feature["input_ids"], "attention_mask": feature["attention_mask"]}
            for feature in features
        ]
        batch = self.tokenizer.pad(token_features, padding=True, return_tensors="pt")
        max_length = batch["input_ids"].shape[1]
        padding_side = self.tokenizer.padding_side
        padded_labels = []
        for feature in features:
            padding = [-100] * (max_length - len(feature["labels"]))
            labels = feature["labels"]
            padded_labels.append(padding + labels if padding_side == "left" else labels + padding)
        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch


def train(args: argparse.Namespace) -> str:
    if args.qlora and not torch.cuda.is_available():
        raise RuntimeError("QLoRA requires CUDA; use --qlora only in a GPU environment")
    if args.qlora:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as error:
            raise RuntimeError("QLoRA requires the optional bitsandbytes dependency") from error

    tracking_uri = args.tracking_uri or Settings.from_env().mlflow_tracking_uri
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(args.experiment)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=args.base_model_revision)
    original_chat_template = tokenizer.chat_template
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    quantization = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
        )
        if args.qlora
        else None
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        revision=args.base_model_revision,
        torch_dtype="auto" if torch.cuda.is_available() else torch.float32,
        quantization_config=quantization,
        device_map="auto" if args.qlora else None,
    )
    if args.qlora:
        model = prepare_model_for_kbit_training(model)
    if not args.qlora and torch.cuda.is_available():
        model = model.to("cuda")
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type=TaskType.CAUSAL_LM,
        ),
    )

    def tokenize(row: dict[str, object]) -> dict[str, list[int]]:
        return tokenize_assistant_only(tokenizer, row["messages"], args.max_length)

    train_rows = _load_rows(args.train)
    validation_rows = _load_rows(args.validation)
    dataset_info_path = args.dataset_info or args.train.parent / "dataset-info.json"
    dataset_info = (
        json.loads(dataset_info_path.read_text(encoding="utf-8"))
        if dataset_info_path.is_file()
        else None
    )
    if dataset_info and (
        dataset_info.get("train_count") != len(train_rows)
        or dataset_info.get("validation_count") != len(validation_rows)
    ):
        raise ValueError("dataset manifest counts do not match the training/validation JSONL files")
    if args.dvc_pointer and not args.dvc_pointer.is_file():
        raise FileNotFoundError(f"DVC dataset pointer not found: {args.dvc_pointer}")
    try:
        train_dataset = Dataset.from_list(train_rows).map(tokenize, remove_columns=["messages"])
        validation_dataset = Dataset.from_list(validation_rows).map(
            tokenize, remove_columns=["messages"]
        )
    finally:
        tokenizer.chat_template = original_chat_template
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with mlflow.start_run() as run:
        mlflow.log_params(
            {
                "base_model": args.base_model,
                "base_model_revision": args.base_model_revision or "unresolved-default",
                "train_records": len(train_rows),
                "validation_records": len(validation_rows),
                "qlora": args.qlora,
                "lora_rank": args.lora_rank,
                "lora_alpha": args.lora_alpha,
                "learning_rate": args.learning_rate,
                "epochs": args.epochs,
                "seed": args.seed,
                "max_length": args.max_length,
                **(
                    {
                        "dataset": dataset_info["dataset"],
                        "dataset_split": dataset_info["split"],
                        "dataset_revision": dataset_info["revision"],
                        "dataset_seed": dataset_info["seed"],
                        "dataset_sample_count": dataset_info["sample_count"],
                        "dataset_validation_fraction": dataset_info["validation_fraction"],
                        "dataset_test_fraction": dataset_info["test_fraction"],
                        "dataset_test_count": dataset_info["test_count"],
                    }
                    if dataset_info
                    else {}
                ),
            }
        )
        if args.dvc_pointer:
            mlflow.log_artifact(str(args.dvc_pointer), artifact_path="dataset-version")
        if dataset_info_path.is_file():
            mlflow.log_artifact(str(dataset_info_path), artifact_path="dataset-version")
        training_args = TrainingArguments(
            output_dir=str(args.output_dir / "checkpoints"),
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            logging_steps=10,
            save_strategy="epoch",
            eval_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            gradient_checkpointing=args.qlora,
            report_to=[],
            seed=args.seed,
            fp16=bool(torch.cuda.is_available() and not torch.cuda.is_bf16_supported()),
            bf16=bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported()),
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=validation_dataset,
            data_collator=AssistantOnlyCollator(tokenizer),
        )
        result = trainer.train()
        validation_metrics = trainer.evaluate()
        mlflow.log_metrics(
            {
                key: float(value)
                for key, value in validation_metrics.items()
                if isinstance(value, (int, float))
            }
        )
        adapter_dir = args.output_dir / "adapter"
        trainer.model.save_pretrained(adapter_dir)
        tokenizer.save_pretrained(adapter_dir)
        if args.qlora:
            merge_base = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                revision=args.base_model_revision,
                torch_dtype="auto" if torch.cuda.is_available() else torch.float32,
            )
            merge_model = PeftModel.from_pretrained(merge_base, adapter_dir)
            deploy_model = merge_model.merge_and_unload(safe_merge=True)
        else:
            deploy_model = trainer.model.merge_and_unload(safe_merge=True)
        merged_dir = args.output_dir / "merged"
        deploy_model.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)
        mlflow.log_artifacts(str(merged_dir), artifact_path="merged")
        mlflow.log_metrics(
            {
                key: float(value)
                for key, value in result.metrics.items()
                if isinstance(value, (int, float))
            }
        )
        mlflow.log_artifacts(str(adapter_dir), artifact_path="adapter")
        inference_pipeline = pipeline(
            "text-generation", model=deploy_model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1
        )
        model_info = log_model(
            transformers_model=inference_pipeline,
            artifact_path="model",
            registered_model_name=args.registered_model,
        )
        mlflow.set_tag("model_artifact_uri", model_info.model_uri)
        run_info_path = args.output_dir / "run-info.json"
        run_info_path.write_text(
            json.dumps(
                {
                    "run_id": run.info.run_id,
                    "model_name": args.registered_model,
                    "base_model": args.base_model,
                    "base_model_revision": args.base_model_revision or "unresolved-default",
                    "model_uri": model_info.model_uri,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        mlflow.log_artifact(str(run_info_path))
        LOGGER.info("Training complete: run_id=%s model_uri=%s", run.info.run_id, model_info.model_uri)
        return run.info.run_id


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--base-model-revision")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", "--eval", dest="validation", type=Path, required=True)
    parser.add_argument("--dataset-info", type=Path, default=None)
    parser.add_argument("--dvc-pointer", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/qwen-lora"))
    parser.add_argument("--registered-model", default="qwen2.5-1.5b-instruct-lora")
    parser.add_argument("--tracking-uri", default=None)
    parser.add_argument("--experiment", default="qwen2.5-1.5b-instruct")
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qlora", action="store_true")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
