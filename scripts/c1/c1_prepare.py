#!/usr/bin/env python3
"""Create the fixed C1 manifest without exposing OCR text in its public fields."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def _text(item: dict[str, Any]) -> str:
    data = item.get("data") or {}
    return str(data.get("ocr_text") or data.get("text") or item.get("report") or "").strip()


def _sha256(item: dict[str, Any]) -> str:
    return hashlib.sha256(_text(item).encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _git(repo: Path, *args: str) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()
    except subprocess.CalledProcessError:
        return "UNAVAILABLE"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    repo = args.repo_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_dir = repo / "data" / "kv_ner_prepared"
    val_tasks = json.loads((data_dir / "val_9010.json").read_text(encoding="utf-8"))
    eval_rows = _read_jsonl(data_dir / "val_eval_9010.jsonl")

    task_by_hash: dict[str, dict[str, Any]] = {}
    for task in val_tasks:
        digest = _sha256(task)
        if not digest:
            raise ValueError("val_9010 contains an empty OCR task")
        if digest in task_by_hash:
            raise ValueError("val_9010 OCR hash is not unique")
        task_by_hash[digest] = task

    manifest: list[dict[str, Any]] = []
    subset: list[dict[str, Any]] = []
    filtered: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    eval_hashes: set[str] = set()
    for row in eval_rows:
        sample_id = str(row.get("report_index") or "")
        digest = _sha256(row)
        spans = row.get("spans") or {}
        reasons: list[str] = []
        if not sample_id:
            reasons.append("missing_report_index")
        if sample_id in seen_ids:
            reasons.append("duplicate_report_index")
        if not _text(row):
            reasons.append("empty_ocr_text")
        if not spans:
            reasons.append("empty_gold_spans")
        task = task_by_hash.get(digest)
        if task is None:
            reasons.append("no_matching_labelstudio_task")
        if reasons:
            filtered.append({"sample_id": sample_id or None, "reason": reasons})
            continue
        seen_ids.add(sample_id)
        eval_hashes.add(digest)
        manifest.append(
            {
                "sample_id": sample_id,
                "source_task_id": str(task.get("id") or ""),
                "ocr_sha256": digest,
                "gold_key_count": len(spans),
                "status": "included",
            }
        )
        subset.append(task)

    for task in val_tasks:
        if _sha256(task) not in eval_hashes:
            filtered.append(
                {
                    "sample_id": None,
                    "source_task_id": str(task.get("id") or ""),
                    "reason": ["source_val_task_absent_from_val_eval"],
                }
            )

    if filtered and any(x.get("sample_id") for x in filtered):
        raise RuntimeError(f"evaluation rows need a common exclusion rule: {filtered!r}")
    if len(manifest) != len(eval_rows):
        raise RuntimeError(f"expected every val_eval row to be eligible, got {len(manifest)}/{len(eval_rows)}")
    if len(subset) != len(eval_rows):
        raise RuntimeError("BERT input subset does not match manifest")

    (out / "eval_manifest.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in manifest), encoding="utf-8"
    )
    (out / "filtered_samples.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in filtered), encoding="utf-8"
    )
    # This file remains on the RTX 4090 host and is only an input adapter for the
    # existing BERT predictor; it is never copied off-host.
    (out / "bert_input_manifest_subset.json").write_text(
        json.dumps(subset, ensure_ascii=False), encoding="utf-8"
    )
    protocol = {
        "split": "content-deduplicated 90/10",
        "seed": 42,
        "train_count": 13128,
        "evaluation_source_count": len(eval_rows),
        "manifest_count": len(manifest),
        "filtering_policy": "No val_eval_9010 sample is excluded. One val_9010 task is absent from val_eval_9010 and is logged separately.",
        "repo_commit": _git(repo, "rev-parse", "HEAD"),
        "repo_status": _git(repo, "status", "--short"),
    }
    (out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": len(manifest), "filtered_records": len(filtered)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
