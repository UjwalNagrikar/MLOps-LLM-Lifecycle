"""Content-addressed publication of approved merged model artifacts to S3."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def publish_model_directory(
    model_dir: Path,
    s3_prefix: str,
    model_name: str,
    model_version: str,
    s3_client: Any | None = None,
) -> tuple[str, str]:
    """Upload a complete merged model under a versioned, content-addressed S3 prefix."""
    if not model_dir.is_dir():
        raise ValueError(f"model directory does not exist: {model_dir}")
    files = sorted(path for path in model_dir.rglob("*") if path.is_file())
    if not any(path.name == "config.json" for path in files):
        raise ValueError("model artifact is missing config.json")
    if not any(path.suffix in {".safetensors", ".bin"} for path in files):
        raise ValueError("model artifact is missing model weights")
    parsed = urlparse(s3_prefix)
    if parsed.scheme != "s3" or not parsed.netloc or parsed.query or parsed.fragment:
        raise ValueError("s3_prefix must be an s3://bucket/optional/prefix URI")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", model_name) or not re.fullmatch(
        r"[A-Za-z0-9._-]+", str(model_version)
    ):
        raise ValueError("model_name and model_version must be non-empty path-safe values")

    manifest = [
        {"path": path.relative_to(model_dir).as_posix(), "sha256": _file_sha256(path)}
        for path in files
    ]
    content_digest = hashlib.sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    base_key = "/".join(
        part.strip("/")
        for part in (parsed.path, model_name, str(model_version), content_digest)
        if part.strip("/")
    )
    storage_uri = f"s3://{parsed.netloc}/{base_key}/"
    manifest_key = f"{base_key}/release-manifest.json"

    if s3_client is None:
        import boto3

        s3_client = boto3.client(
            "s3", endpoint_url=os.getenv("MLFLOW_S3_ENDPOINT_URL") or None
        )
    bucket = parsed.netloc
    versioning = s3_client.get_bucket_versioning(Bucket=bucket)
    if versioning.get("Status") != "Enabled":
        raise RuntimeError(f"S3 bucket versioning must be enabled: {bucket}")
    try:
        existing = s3_client.get_object(Bucket=bucket, Key=manifest_key)
    except Exception as error:
        error_code = getattr(error, "response", {}).get("Error", {}).get("Code")
        if error_code not in {"404", "NoSuchKey", "NotFound"}:
            raise
        existing = None

    if existing is not None:
        recorded = json.loads(existing["Body"].read().decode("utf-8"))
        if recorded.get("content_digest") != content_digest or recorded.get("files") != manifest:
            raise RuntimeError(f"immutable model release already exists with different contents: {storage_uri}")
        return storage_uri, content_digest

    for path, file_record in zip(files, manifest):
        relative_path = file_record["path"]
        key = f"{base_key}/{relative_path}"
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        s3_client.upload_file(
            str(path),
            bucket,
            key,
            ExtraArgs={"ContentType": content_type, "Metadata": {"sha256": file_record["sha256"]}},
        )
    release_manifest = {
        "model_name": model_name,
        "model_version": str(model_version),
        "content_digest": content_digest,
        "files": manifest,
    }
    s3_client.put_object(
        Bucket=bucket,
        Key=manifest_key,
        Body=json.dumps(release_manifest, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    return storage_uri, content_digest
