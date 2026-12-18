import pytest

from ml_platform.sft import assistant_only_labels, tokenize_assistant_only


def test_assistant_only_labels_mask_prompt_tokens():
    assert assistant_only_labels([10, 11, 12, 13], [0, 0, 1, 1]) == [-100, -100, 12, 13]


def test_assistant_only_labels_reject_empty_assistant_mask():
    with pytest.raises(ValueError, match="no assistant tokens"):
        assistant_only_labels([10, 11], [0, 0])


class FakeTokenizer:
    chat_template = "Qwen chat template without generation markers"

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["return_assistant_tokens_mask"] is True
        assert "{% generation %}" in self.chat_template
        return {
            "input_ids": [1, 2, 3, 4],
            "attention_mask": [1, 1, 1, 1],
            "assistant_masks": [0, 0, 1, 1],
        }


def test_tokenizer_uses_assistant_spans_and_qwen_generation_template():
    encoded = tokenize_assistant_only(
        FakeTokenizer(),
        [{"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}],
        max_length=128,
    )

    assert encoded["labels"] == [-100, -100, 3, 4]
