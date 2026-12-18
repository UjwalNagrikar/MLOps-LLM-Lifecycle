"""Assistant-only supervised fine-tuning preprocessing."""

from __future__ import annotations

from typing import Any


def qwen_training_template(tokenizer: Any) -> None:
    """Install a Qwen chat template that exposes assistant spans to Transformers."""
    template = tokenizer.chat_template
    if isinstance(template, list):
        template = template[0]["template"]
    if not isinstance(template, str):
        raise ValueError("the tokenizer must provide a chat template")
    if "{% generation %}" in template:
        return
    tokenizer.chat_template = (
        "{%- for message in messages %}"
        "{{- '<|im_start|>' + message['role'] + '\\n' }}"
        "{%- if message['role'] == 'assistant' %}"
        "{% generation %}{{- message['content'] }}{% endgeneration %}"
        "{%- else %}{{- message['content'] }}{%- endif %}"
        "{{- '<|im_end|>\\n' }}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
    )


def tokenize_assistant_only(
    tokenizer: Any, messages: list[dict[str, str]], max_length: int
) -> dict[str, list[int]]:
    qwen_training_template(tokenizer)
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        truncation=True,
        max_length=max_length,
        add_generation_prompt=False,
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask", [1] * len(input_ids))
    assistant_mask = encoded.get("assistant_masks")
    if assistant_mask is None:
        raise RuntimeError(
            "tokenizer did not return assistant token masks; verify its chat template"
        )
    if len(input_ids) != len(attention_mask) or len(input_ids) != len(assistant_mask):
        raise ValueError("tokenizer returned inconsistent token and assistant-mask lengths")
    labels = assistant_only_labels(input_ids, assistant_mask)
    return {
        "input_ids": [int(token_id) for token_id in input_ids],
        "attention_mask": [int(mask) for mask in attention_mask],
        "labels": labels,
    }


def assistant_only_labels(input_ids: list[int], assistant_mask: list[int]) -> list[int]:
    """Mask non-assistant tokens in a token sequence; exposed for focused tests."""
    if len(input_ids) != len(assistant_mask):
        raise ValueError("input_ids and assistant_mask lengths must match")
    labels = [
        int(token_id) if is_assistant else -100
        for token_id, is_assistant in zip(input_ids, assistant_mask)
    ]
    if not any(label != -100 for label in labels):
        raise ValueError("conversation has no assistant tokens available for training")
    return labels
