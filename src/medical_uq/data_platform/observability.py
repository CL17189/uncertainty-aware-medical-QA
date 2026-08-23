from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def publish_quality_metrics(
    report: dict[str, Any],
    dataset_version: str,
    *,
    namespace: str = "MedicalQADataPlatform",
    client=None,
) -> None:
    if client is None:
        import boto3

        client = boto3.client("cloudwatch")
    summary = report["summary"]
    dimensions = [{"Name": "DatasetVersion", "Value": dataset_version}]
    timestamp = datetime.now(UTC)
    client.put_metric_data(
        Namespace=namespace,
        MetricData=[
            {
                "MetricName": name,
                "Dimensions": dimensions,
                "Timestamp": timestamp,
                "Value": float(summary[field]),
                "Unit": "Count",
            }
            for name, field in (
                ("ValidRows", "valid_rows"),
                ("QualityErrors", "errors"),
                ("QualityWarnings", "warnings"),
                ("DuplicatesRemoved", "duplicates_removed"),
            )
        ],
    )
