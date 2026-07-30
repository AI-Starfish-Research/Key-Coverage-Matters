#!/usr/bin/env python3
"""Evaluate a fixed DocILE validation partition without emitting document text."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


META_KEYS = {"report_title", "report", "report_index", "meta", "report_composed"}


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def validation_field_instances(path: Path) -> tuple[int, int]:
    documents = 0
    instances = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            documents += 1
            instances += sum(1 for key in record if key not in META_KEYS)
    return documents, instances


def stable_id(sample: dict[str, Any], row_index: int) -> str:
    identity = [
        sample.get("report_index"),
        sample.get("report_id"),
        sample.get("question_key"),
        sample.get("chunk_index"),
        row_index,
    ]
    payload = json.dumps(identity, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--precomputed", required=True)
    parser.add_argument("--validation-jsonl", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--invalid", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForQuestionAnswering

    samples: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    with Path(args.precomputed).open(encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
                required = {"input_ids", "start_positions", "end_positions"}
                missing = sorted(required.difference(sample))
                if missing:
                    invalid.append({"row_index": row_index, "reason": "missing_fields", "fields": missing})
                    continue
                sample["_row_index"] = row_index
                samples.append(sample)
            except Exception as exc:
                invalid.append({"row_index": row_index, "reason": type(exc).__name__})

    model = AutoModelForQuestionAnswering.from_pretrained(args.model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    predictions: list[dict[str, Any]] = []
    n_positive = 0
    exact_hits = 0
    overlap_sum = 0.0

    def collate(batch: list[dict[str, Any]]):
        max_len = max(len(sample["input_ids"]) for sample in batch)
        tensors: dict[str, list[list[int]]] = {
            "input_ids": [],
            "attention_mask": [],
            "token_type_ids": [],
        }
        gold_start: list[int] = []
        gold_end: list[int] = []
        for sample in batch:
            length = len(sample["input_ids"])
            pad = max_len - length
            tensors["input_ids"].append(sample["input_ids"] + [0] * pad)
            tensors["attention_mask"].append(
                sample.get("attention_mask", [1] * length) + [0] * pad
            )
            tensors["token_type_ids"].append(
                sample.get("token_type_ids", [0] * length) + [0] * pad
            )
            gold_start.append(int(sample["start_positions"]))
            gold_end.append(int(sample["end_positions"]))
        return (
            {key: torch.tensor(value, dtype=torch.long) for key, value in tensors.items()},
            torch.tensor(gold_start, dtype=torch.long),
            torch.tensor(gold_end, dtype=torch.long),
        )

    with torch.no_grad():
        for offset in range(0, len(samples), args.batch_size):
            batch = samples[offset : offset + args.batch_size]
            tensors, gold_start, gold_end = collate(batch)
            tensors = {key: value.to(device) for key, value in tensors.items()}
            output = model(**tensors, return_dict=True)
            valid_mask = (tensors["attention_mask"] == 1) & (tensors["token_type_ids"] == 1)
            valid_mask[:, 0] = True
            start_logits = output.start_logits.clone()
            end_logits = output.end_logits.clone()
            start_logits[~valid_mask] = -1e9
            end_logits[~valid_mask] = -1e9
            pred_start = start_logits.argmax(-1).cpu()
            pred_end = torch.maximum(end_logits.argmax(-1).cpu(), pred_start)

            for index, sample in enumerate(batch):
                gs = int(gold_start[index])
                ge = int(gold_end[index])
                ps = int(pred_start[index])
                pe = int(pred_end[index])
                positive = not (gs == 0 and ge == 0)
                exact = bool(positive and ps == gs and pe == ge)
                overlap = 0.0
                if positive:
                    intersection = max(0, min(pe, ge) - max(ps, gs) + 1)
                    pred_len = max(1, pe - ps + 1)
                    gold_len = max(1, ge - gs + 1)
                    overlap = 2.0 * intersection / (pred_len + gold_len)
                    n_positive += 1
                    exact_hits += int(exact)
                    overlap_sum += overlap
                predictions.append(
                    {
                        "instance_id": stable_id(sample, int(sample["_row_index"])),
                        "row_index": int(sample["_row_index"]),
                        "positive": positive,
                        "gold_start": gs,
                        "gold_end": ge,
                        "pred_start": ps,
                        "pred_end": pe,
                        "exact": exact,
                        "overlap_f1": round(overlap, 8),
                    }
                )

    n_documents, n_total_fields = validation_field_instances(Path(args.validation_jsonl))
    summary = {
        "validation_documents": n_documents,
        "validation_field_instances": n_total_fields,
        "evaluated_query_chunks": len(samples),
        "invalid_query_chunks": len(invalid),
        "covered_field_instances": n_positive,
        "instance_coverage": n_positive / max(1, n_total_fields),
        "correctly_recalled_field_instances": exact_hits,
        "conditional_exact": exact_hits / max(1, n_positive),
        "conditional_overlap": overlap_sum / max(1, n_positive),
        "aggregation": "pooled instance micro",
        "prediction_payload": "numeric token spans only; no document or prediction text",
        "model_dir": str(Path(args.model_dir).resolve()),
        "precomputed": str(Path(args.precomputed).resolve()),
    }
    write_jsonl(predictions, Path(args.predictions))
    write_jsonl(invalid, Path(args.invalid))
    Path(args.summary).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
