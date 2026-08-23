from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_uq.data_platform.observability import publish_quality_metrics
from medical_uq.data_platform.pipeline import DataQualityError, build_dataset_version, read_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="SageMaker Processing entry point for Medical QA data.")
    parser.add_argument("--raw-root", default="/opt/ml/processing/input/raw")
    parser.add_argument("--output-root", default="/opt/ml/processing/output")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--cloudwatch-namespace")
    args = parser.parse_args()

    try:
        result = build_dataset_version(args.raw_root, args.output_root, args.dataset_version)
        report = json.loads(result.quality_report_path.read_text(encoding="utf-8"))
    except DataQualityError:
        version_dir = args.dataset_version if args.dataset_version.startswith("v") else f"v{args.dataset_version}"
        report_path = Path(args.output_root) / "quality_reports" / f"{version_dir}.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if args.cloudwatch_namespace:
            publish_quality_metrics(report, args.dataset_version, namespace=args.cloudwatch_namespace)
        raise
    if args.cloudwatch_namespace:
        publish_quality_metrics(report, result.dataset_version, namespace=args.cloudwatch_namespace)
    print(json.dumps(read_manifest(result.manifest_path), indent=2))


if __name__ == "__main__":
    main()
