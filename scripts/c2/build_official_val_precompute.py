#!/usr/bin/env python3
"""Build DocILE official-validation EBQA precomputed samples.

The existing DocILE sweep uses a stable hash hold-out from its training JSONL
for early stopping.  This tool prepares the separately supplied official
validation JSONL so the final instance-level evaluator can score every official
validation sample with ``--eval_ratio 1.0``.

It emits aggregate metadata only; the precomputed JSONL remains on the
execution host because it contains document text and token offsets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _count_jsonl(path: Path) -> int:
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _write_jsonl(samples: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            handle.write(json.dumps(sample, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Precompute the fixed public DocILE validation partition for EBQA evaluation."
    )
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--input", required=True, help="Official DocILE val.jsonl")
    parser.add_argument("--report-struct", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--max-tokens-ctx", type=int, default=500)
    parser.add_argument("--max-answer-len", type=int, default=512)
    parser.add_argument("--chunk-mode", default="budget")
    args = parser.parse_args()

    repo_root = Path(args.repo_root).resolve()
    input_path = Path(args.input).resolve()
    struct_path = Path(args.report_struct).resolve()
    output_path = Path(args.output).resolve()
    metadata_path = Path(args.metadata).resolve()
    if not input_path.is_file():
        raise SystemExit(f"missing validation input: {input_path}")
    if not struct_path.is_file():
        raise SystemExit(f"missing Top-N report structure: {struct_path}")

    sys.path.insert(0, str(repo_root))
    from pre_struct.ebqa.da_core.dataset import EnhancedQADataset

    dataset = EnhancedQADataset(
        data_path=str(input_path),
        tokenizer_name=args.tokenizer,
        report_struct_path=str(struct_path),
        max_seq_len=args.max_seq_len,
        max_tokens_ctx=args.max_tokens_ctx,
        max_answer_len=args.max_answer_len,
        use_question_templates=True,
        only_title_keys=True,
        inference_mode=False,
        dynamic_answer_length=True,
        autobuild=True,
        show_progress=False,
        keep_debug_fields=False,
        chunk_mode=args.chunk_mode,
    )
    _write_jsonl(dataset.samples, output_path)

    metadata = {
        "purpose": "C2 official DocILE validation precompute",
        "input": str(input_path),
        "input_records": _count_jsonl(input_path),
        "input_sha256": _sha256(input_path),
        "report_struct": str(struct_path),
        "report_struct_sha256": _sha256(struct_path),
        "tokenizer": args.tokenizer,
        "max_seq_len": args.max_seq_len,
        "max_tokens_ctx": args.max_tokens_ctx,
        "max_answer_len": args.max_answer_len,
        "chunk_mode": args.chunk_mode,
        "precomputed_samples": len(dataset.samples),
        "output": str(output_path),
        "output_sha256": _sha256(output_path),
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
