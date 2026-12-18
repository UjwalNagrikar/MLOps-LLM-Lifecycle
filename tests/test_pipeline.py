import json
import sys

from ml_platform import pipeline


def test_pipeline_versions_data_trains_and_evaluates(monkeypatch, tmp_path):
    commands = []

    def fake_run_step(command, env=None):
        commands.append(command)
        if "ml_platform.training" in command:
            output_dir = tmp_path / command[command.index("--output-dir") + 1]
            output_dir.mkdir(parents=True)
            (output_dir / "run-info.json").write_text(json.dumps({"run_id": "observed-run"}))

    monkeypatch.setattr(pipeline, "run_step", fake_run_step)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "pipeline",
            "--max-samples",
            "10",
            "--output-dir",
            str(tmp_path / "run"),
            "--version-data",
            "--dvc-remote-url",
            "s3://test-bucket/dvc",
            "--evaluate-after-training",
        ],
    )

    pipeline.main()

    assert [command[1:3] for command in commands] == [
        ["-m", "ml_platform.data"],
        ["remote", "modify"],
        ["add", "data/processed"],
        ["push"],
        ["-m", "ml_platform.training"],
        ["-m", "ml_platform.evaluation"],
    ]
    assert commands[-1][commands[-1].index("--run-id") + 1] == "observed-run"
    assert commands[-1][commands[-1].index("--test") + 1] == "data/processed/test.jsonl"
    assert commands[4][commands[4].index("--dvc-pointer") + 1] == "data/processed.dvc"
