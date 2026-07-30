#!/usr/bin/env python3
"""Export a field-level inventory without copying clinical-report content.

The private source has the shape ``report type -> canonical key -> metadata``.
Only report-type labels, canonical key labels, and their aliases are exported.
Values, OCR text, document identifiers, and metadata fields other than aliases
are deliberately excluded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


SENSITIVE_PATTERNS = {
    "phone": re.compile(r"(?<!\\d)1[3-9]\\d{9}(?!\\d)"),
    "national_id": re.compile(r"(?<!\\d)\\d{17}[\\dXx](?!\\w)"),
    "email": re.compile(r"@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}"),
    "url": re.compile(r"https?://"),
    "local_path": re.compile(r"(^|[\\\\/])(?:Users|home|data|mnt)([\\\\/]|$)"),
}


def _load(path: Path) -> dict[str, dict[str, dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("expected a report-type dictionary")
    return data


def _strings(payload: Any):
    if isinstance(payload, dict):
        for key, value in payload.items():
            yield str(key)
            yield from _strings(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from _strings(value)
    elif isinstance(payload, str):
        yield payload


def _assert_no_identifier_patterns(payload: Any) -> None:
    hits = {
        name: sum(bool(pattern.search(value)) for value in _strings(payload))
        for name, pattern in SENSITIVE_PATTERNS.items()
    }
    if any(hits.values()):
        raise ValueError(f"release blocked by sensitive-pattern hits: {hits}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    source = _load(args.source)
    inventory: dict[str, list[str]] = {}
    aliases: dict[str, dict[str, list[str]]] = {}
    for report_type, fields in source.items():
        if not isinstance(fields, dict):
            raise ValueError(f"invalid field mapping for {report_type!r}")
        inventory[report_type] = sorted(str(key) for key in fields)
        aliases[report_type] = {}
        for canonical_key, metadata in fields.items():
            raw_aliases = metadata.get("别名", []) if isinstance(metadata, dict) else []
            if not isinstance(raw_aliases, list) or not all(
                isinstance(alias, str) for alias in raw_aliases
            ):
                raise ValueError(f"invalid alias list for {canonical_key!r}")
            aliases[report_type][str(canonical_key)] = sorted(set(raw_aliases))

    source_hash = hashlib.sha256(args.source.read_bytes()).hexdigest()
    common = {
        "schema_version": "1.0",
        "source_sha256": source_hash,
        "scope": (
            "Field-level inventory snapshot used by the documented E1/E3 "
            "proxy-hospital key-yield analysis. It is not the historical C0 "
            "Top-N inventory or a release of clinical reports."
        ),
    }
    inventory_payload = {
        **common,
        "report_type_count": len(inventory),
        "canonical_key_count": sum(len(keys) for keys in inventory.values()),
        "report_types": inventory,
    }
    aliases_payload = {
        **common,
        "alias_count": sum(
            len(values)
            for by_key in aliases.values()
            for values in by_key.values()
        ),
        "aliases": aliases,
    }
    _assert_no_identifier_patterns(inventory_payload)
    _assert_no_identifier_patterns(aliases_payload)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for filename, payload in (
        ("canonical_inventory.json", inventory_payload),
        ("alias_mappings.json", aliases_payload),
    ):
        (args.out_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
