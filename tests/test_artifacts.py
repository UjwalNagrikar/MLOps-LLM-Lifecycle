from io import BytesIO
import json

from ml_platform.artifacts import publish_model_directory


class FakeS3:
    def __init__(self):
        self.objects = {}
        self.uploads = []

    def get_bucket_versioning(self, Bucket):
        return {"Status": "Enabled"}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            error = RuntimeError("object not found")
            error.response = {"Error": {"Code": "NoSuchKey"}}
            raise error
        return {"Body": BytesIO(self.objects[Key])}

    def upload_file(self, Filename, Bucket, Key, ExtraArgs):
        with open(Filename, "rb") as handle:
            self.objects[Key] = handle.read()
        self.uploads.append(Key)

    def put_object(self, Bucket, Key, Body, ContentType):
        self.objects[Key] = Body


def test_model_publication_is_content_addressed_and_idempotent(tmp_path):
    model_dir = tmp_path / "merged"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"model_type":"qwen2"}')
    (model_dir / "model.safetensors").write_bytes(b"weights")
    client = FakeS3()

    first_uri, first_digest = publish_model_directory(
        model_dir, "s3://approved-models/releases", "qwen-instruct", "3", client
    )
    second_uri, second_digest = publish_model_directory(
        model_dir, "s3://approved-models/releases", "qwen-instruct", "3", client
    )

    assert first_uri == second_uri
    assert first_digest == second_digest
    assert len(client.uploads) == 2
    manifest_key = (
        first_uri.removeprefix("s3://approved-models/") + "release-manifest.json"
    )
    release = json.loads(client.objects[manifest_key])
    assert release["content_digest"] == first_digest
    (model_dir / "model.safetensors").write_bytes(b"new weights")
    changed_uri, changed_digest = publish_model_directory(
        model_dir, "s3://approved-models/releases", "qwen-instruct", "3", client
    )
    assert changed_uri != first_uri
    assert changed_digest != first_digest


def test_model_publication_requires_versioned_bucket(tmp_path):
    class UnversionedS3(FakeS3):
        def get_bucket_versioning(self, Bucket):
            return {}

    model_dir = tmp_path / "merged"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (model_dir / "pytorch_model.bin").write_bytes(b"weights")

    import pytest

    with pytest.raises(RuntimeError, match="versioning must be enabled"):
        publish_model_directory(
            model_dir, "s3://approved-models/releases", "qwen-instruct", "3", UnversionedS3()
        )
