"""File I/O helpers including memory-efficient JSON streaming and atomic writes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import yaml

try:
    import ijson  # type: ignore
except ImportError:  # pragma: no cover - optional fallback for minimal local env
    ijson = None


def ensure_dir(path: Path) -> Path:
    """Ensure directory exists and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, data: Any, indent: int = 2) -> Path:
    """Write JSON atomically via a temporary file in the same directory."""
    ensure_dir(path.parent)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
    tmp_path.replace(path)
    return path


def read_json(path: Path) -> Any:
    """Read a JSON file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_yaml(path: Path, data: Any) -> Path:
    """Write YAML atomically via a temporary file."""
    ensure_dir(path.parent)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    tmp_path.replace(path)
    return path


def stream_json_array(path: Path, key: str | None = None) -> Iterator[Any]:
    """Stream items from a JSON array (top-level or under `key`) using ijson if installed.

    Falls back to standard `json.load` when `ijson` is unavailable (e.g., small mock tests).
    """
    prefix = f"{key}.item" if key else "item"
    if ijson is not None:
        with path.open("rb") as f:
            yield from ijson.items(f, prefix)
        return

    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    items = payload.get(key, []) if key else payload
    for item in items:
        yield item
