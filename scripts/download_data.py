from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from medical_uq.data_platform.ingestion import ingest_sources, registered_dataset_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Download source-native Medical QA datasets.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=registered_dataset_names(),
        default=registered_dataset_names(),
    )
    parser.add_argument("--output-dir", default="data/raw")
    args = parser.parse_args()
    print(json.dumps(ingest_sources(args.datasets, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
