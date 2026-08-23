from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from medical_uq.data_platform.schema import CanonicalExample, canonical_arrow_schema, examples_to_records


def _json_default(value: object) -> object:
    if hasattr(value, "item"):
        return value.item()  # type: ignore[no-any-return,union-attr]
    if hasattr(value, "tolist"):
        return value.tolist()  # type: ignore[no-any-return,union-attr]
    return str(value)


def write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, default=_json_default) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, default=_json_default) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                rows.append(json.loads(line))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid UTF-8 JSONL at {path}:{line_number}: {exc}") from exc
    return rows


def write_parquet(path: str | Path, examples: Iterable[CanonicalExample]) -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    records = examples_to_records(examples)
    table = pa.Table.from_pylist(records, schema=canonical_arrow_schema())
    pq.write_table(table, target, compression="zstd", version="2.6", write_statistics=True)
    return table.num_rows


def read_parquet(path: str | Path) -> list[CanonicalExample]:
    import pyarrow.parquet as pq

    table = pq.read_table(Path(path))
    return [CanonicalExample.from_mapping(row) for row in table.to_pylist()]


def artifact_metadata(
    path: str | Path,
    *,
    rows: int | None = None,
    relative_to: str | Path | None = None,
) -> dict[str, Any]:
    artifact = Path(path)
    display_path = artifact.relative_to(relative_to).as_posix() if relative_to else artifact.as_posix()
    result: dict[str, Any] = {
        "path": display_path,
        "bytes": artifact.stat().st_size,
    }
    if rows is not None:
        result["rows"] = rows
    return result
