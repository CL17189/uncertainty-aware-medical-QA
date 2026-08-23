from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime

from medical_uq.data_platform.ingestion import ingest_sources, registered_dataset_names
from medical_uq.data_platform.pipeline import build_dataset_version, load_dataset_version, read_manifest
from medical_uq.data_platform.storage import publish_dataset_version


def default_version() -> str:
    return datetime.now(UTC).date().isoformat()


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--raw-root", default="data/raw")
    parser.add_argument("--output-root", default="data")
    parser.add_argument("--dataset-version", default=default_version())
    parser.add_argument("--overwrite", action="store_true")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and publish versioned Medical QA training data.")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest = commands.add_parser("ingest", help="Download source-native JSONL into the raw zone.")
    ingest.add_argument("--datasets", nargs="+", choices=registered_dataset_names(), default=registered_dataset_names())
    ingest.add_argument("--raw-root", default="data/raw")

    build = commands.add_parser("build", help="Normalize, validate, and create Parquet layers.")
    add_build_arguments(build)

    run = commands.add_parser("run", help="Run ingestion and build in one command.")
    run.add_argument("--datasets", nargs="+", choices=registered_dataset_names(), default=registered_dataset_names())
    add_build_arguments(run)
    run.add_argument("--s3-uri")

    publish = commands.add_parser("publish", help="Publish an existing local version to S3.")
    publish.add_argument("--raw-root", default="data/raw")
    publish.add_argument("--output-root", default="data")
    publish.add_argument("--dataset-version", default=default_version())
    publish.add_argument("--s3-uri", required=True)

    args = parser.parse_args()
    if args.command == "ingest":
        print(json.dumps(ingest_sources(args.datasets, args.raw_root), indent=2))
        return

    if args.command == "run":
        ingest_sources(args.datasets, args.raw_root)

    if args.command == "publish":
        result = load_dataset_version(args.output_root, args.dataset_version)
    else:
        result = build_dataset_version(
            raw_root=args.raw_root,
            output_root=args.output_root,
            dataset_version=args.dataset_version,
            overwrite=args.overwrite,
        )
    response = {
        "dataset_version": result.dataset_version,
        "processed_dir": str(result.processed_dir),
        "training_dir": str(result.training_dir),
        "manifest": read_manifest(result.manifest_path),
    }
    if getattr(args, "s3_uri", None):
        response["s3_publish"] = publish_dataset_version(args.raw_root, result, args.s3_uri)
    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
