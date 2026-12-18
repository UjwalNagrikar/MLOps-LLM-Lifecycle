import pytest

from ml_platform.data import normalize_record, split_records, validate_jsonl


def test_normalizes_instruction_with_optional_context():
    result = normalize_record(
        {"instruction": " Explain this ", "input": " a value ", "output": " It is a value "}
    )
    assert result == {
        "messages": [
            {"role": "user", "content": "Explain this\n\na value"},
            {"role": "assistant", "content": "It is a value"},
        ]
    }


def test_rejects_malformed_conversation():
    with pytest.raises(ValueError, match="end with"):
        normalize_record({"messages": [{"role": "user", "content": "hello"}]})


def test_rejects_missing_instruction_response():
    with pytest.raises(ValueError, match="instruction and output"):
        normalize_record({"instruction": "hello"})


def test_validate_jsonl_reports_invalid_line(tmp_path):
    path = tmp_path / "dataset.jsonl"
    path.write_text('{"instruction":"valid","output":"record"}\nnot-json\n')
    with pytest.raises(ValueError, match=r"dataset.jsonl:2"):
        validate_jsonl(path)


def test_split_records_is_reproducible_disjoint_and_three_way():
    records = [
        {"messages": [{"role": "user", "content": str(index)}]}
        for index in range(100)
    ]

    first = split_records(records, 0.1, 0.1, seed=7)
    second = split_records(records, 0.1, 0.1, seed=7)
    partitions = [set(record["messages"][0]["content"] for record in part) for part in first]

    assert first == second
    assert [len(part) for part in first] == [80, 10, 10]
    assert partitions[0].isdisjoint(partitions[1])
    assert partitions[0].isdisjoint(partitions[2])
    assert partitions[1].isdisjoint(partitions[2])


def test_split_records_fails_if_rounding_consumes_training_data():
    with pytest.raises(ValueError, match="leave at least one"):
        split_records(
            [{"messages": []} for _ in range(3)],
            validation_fraction=0.5,
            test_fraction=0.5,
            seed=1,
        )
