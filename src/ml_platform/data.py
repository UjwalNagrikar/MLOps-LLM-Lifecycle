"""Dataset download, normalization, and validation utilities."""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def normalize_record(record: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Convert supported instruction records into user/assistant chat messages."""
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON object")
    messages = record.get("messages")
    if isinstance(messages, list):
        normalized = [
            {"role": str(item["role"]), "content": str(item["content"]).strip()}
            for item in messages
            if isinstance(item, dict)
            and item.get("role") in {"user", "assistant"}
            and isinstance(item.get("content"), str)
            and item["content"].strip()
        ]
    else:
        instruction = record.get("instruction")
        response = record.get("output", record.get("response"))
        if not isinstance(instruction, str) or not isinstance(response, str):
            raise ValueError("record must contain messages or instruction and output/response")
        prompt = instruction.strip()
        extra_input = record.get("input")
        if isinstance(extra_input, str) and extra_input.strip():
            prompt = f"{prompt}\n\n{extra_input.strip()}"
        normalized = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response.strip()},
        ]

    if not normalized or normalized[0]["role"] != "user":
        raise ValueError("conversation must begin with a non-empty user message")
    if normalized[-1]["role"] != "assistant":
        raise ValueError("conversation must end with a non-empty assistant message")
    if not any(item["role"] == "assistant" for item in normalized):
        raise ValueError("conversation must contain an assistant response")
    return {"messages": normalized}


def validate_jsonl(path: Path) -> int:
    """Validate normalized JSONL and return the number of records."""
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                normalize_record(json.loads(line))
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            count += 1
    if count == 0:
        raise ValueError(f"{path} contains no records")
    return count


def split_records(
    records: list[dict[str, list[dict[str, str]]]],
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[list[dict[str, list[dict[str, str]]]], ...]:
    if len(records) < 3:
        raise ValueError("at least three records are required for train/validation/test")
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("validation_fraction and test_fraction must both be positive")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction and test_fraction must sum to less than 1")
    shuffled = records.copy()
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    test_count = max(1, round(len(shuffled) * test_fraction))
    if validation_count + test_count >= len(shuffled):
        raise ValueError("dataset must leave at least one training record")
    validation_records = shuffled[:validation_count]
    test_records = shuffled[validation_count : validation_count + test_count]
    train_records = shuffled[validation_count + test_count :]
    return train_records, validation_records, test_records


def prepare_dataset(
    dataset_name: str,
    split: str,
    revision: str | None,
    output_dir: Path,
    max_samples: int,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[int, int, int]:
    """Download a public HF dataset, deterministically split, and write normalized JSONL."""
    if max_samples < 3:
        raise ValueError("max_samples must be at least 3 for train/validation/test splits")
    if validation_fraction <= 0 or test_fraction <= 0:
        raise ValueError("validation_fraction and test_fraction must both be positive")
    if validation_fraction + test_fraction >= 1:
        raise ValueError("validation_fraction and test_fraction must sum to less than 1")
    from datasets import load_dataset

    source = load_dataset(dataset_name, split=split, revision=revision, streaming=True)
    normalized = [
        normalize_record(dict(record))
        for record in itertools.islice(source, max_samples)
    ]
    if len(normalized) < 3:
        raise ValueError("dataset split must contain at least three records")
    train_records, validation_records, test_records = split_records(
        normalized, validation_fraction, test_fraction, seed
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, records in (
        ("train", train_records),
        ("validation", validation_records),
        ("test", test_records),
    ):
        target = output_dir / f"{name}.jsonl"
        with target.open("w", encoding="utf-8", newline="\n") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        validate_jsonl(target)
        LOGGER.info("Wrote %d %s records to %s", len(records), name, target)
    metadata = {
        "dataset": dataset_name,
        "split": split,
        "revision": revision or "unresolved-default",
        "seed": seed,
        "requested_max_samples": max_samples,
        "sample_count": len(normalized),
        "validation_fraction": validation_fraction,
        "test_fraction": test_fraction,
        "train_count": len(train_records),
        "validation_count": len(validation_records),
        "test_count": len(test_records),
    }
    (output_dir / "dataset-info.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return len(train_records), len(validation_records), len(test_records)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="HuggingFaceH4/ultrachat_200k")
    parser.add_argument("--split", default="train_sft")
    parser.add_argument("--revision")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_count, validation_count, test_count = prepare_dataset(
        args.dataset,
        args.split,
        args.revision,
        args.output_dir,
        args.max_samples,
        args.validation_fraction,
        args.test_fraction,
        args.seed,
    )
    LOGGER.info(
        "Dataset preparation complete: train=%d validation=%d test=%d",
        train_count,
        validation_count,
        test_count,
    )


if __name__ == "__main__":
    main()
