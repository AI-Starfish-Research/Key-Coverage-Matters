#!/usr/bin/env python3
"""Verify a C0 package against the review-safe SHA-256 manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    results = []
    for relative, expected in manifest["files"].items():
        path = args.root / relative
        if not path.is_file():
            results.append({"path": relative, "status": "missing", "expected_sha256": expected})
            continue
        actual = sha256(path)
        results.append(
            {
                "path": relative,
                "status": "match" if actual == expected else "mismatch",
                "expected_sha256": expected,
                "actual_sha256": actual,
                "bytes": path.stat().st_size,
            }
        )

    counts = {
        status: sum(item["status"] == status for item in results)
        for status in ("match", "missing", "mismatch")
    }
    report = {
        "protocol_id": manifest["protocol_id"],
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_root": str(args.root.resolve()),
        "counts": counts,
        "files": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    os.chmod(args.out, 0o600)
    print(json.dumps(counts, sort_keys=True))
    if counts["missing"] or counts["mismatch"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
