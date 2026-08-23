from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from medical_uq.data_platform.pipeline import BuildResult


@dataclass(frozen=True, slots=True)
class S3Location:
    bucket: str
    prefix: str


def parse_s3_uri(uri: str) -> S3Location:
    if not uri.startswith("s3://"):
        raise ValueError("Destination must use the s3:// scheme.")
    bucket, _, prefix = uri[5:].partition("/")
    if not bucket:
        raise ValueError("S3 destination is missing a bucket name.")
    return S3Location(bucket=bucket, prefix=prefix.strip("/"))


def _object_key(location: S3Location, relative_path: str) -> str:
    return "/".join(part for part in (location.prefix, relative_path.strip("/")) if part)


def _upload_tree(client, local_root: Path, location: S3Location, remote_root: str) -> list[str]:
    uploaded: list[str] = []
    for path in sorted(item for item in local_root.rglob("*") if item.is_file()):
        relative = path.relative_to(local_root).as_posix()
        key = _object_key(location, f"{remote_root}/{relative}")
        client.upload_file(str(path), location.bucket, key)
        uploaded.append(f"s3://{location.bucket}/{key}")
    return uploaded


def publish_dataset_version(
    raw_root: str | Path,
    build: BuildResult,
    destination: str,
    *,
    client=None,
) -> dict:
    """Publish raw, processed, and training zones using the same local layout."""
    if client is None:
        import boto3

        client = boto3.client("s3")
    location = parse_s3_uri(destination)
    version_dir = build.processed_dir.name
    objects = []
    objects.extend(_upload_tree(client, Path(raw_root), location, "raw"))
    objects.extend(_upload_tree(client, build.processed_dir, location, f"processed/{version_dir}"))
    objects.extend(_upload_tree(client, build.training_dir, location, f"training/{version_dir}"))
    return {
        "destination": destination.rstrip("/"),
        "dataset_version": build.dataset_version,
        "objects_uploaded": len(objects),
        "objects": objects,
    }
