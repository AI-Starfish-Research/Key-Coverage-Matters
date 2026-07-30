#!/usr/bin/env python3
"""Evaluate unseen surface-form keys on the frozen C1 valid manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def edge3(value: Any, fn: Any) -> Any:
    if isinstance(value, str):
        result = fn(value, max_remove=3)
        return result[0] if isinstance(result, tuple) else result
    if isinstance(value, list):
        return [edge3(item, fn) for item in value]
    if isinstance(value, dict):
        return {key: edge3(item, fn) for key, item in value.items()}
    return value


def metric(result: dict[str, Any]) -> dict[str, Any]:
    tp = int(result["true_positives"])
    fp = int(result["false_positives"])
    fn = int(result["false_negatives"])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": round(precision, 8),
        "recall": round(recall, 8),
        "f1": round(f1, 8),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--bert-predictions", type=Path, required=True)
    parser.add_argument("--qwen06-predictions", type=Path, required=True)
    parser.add_argument("--qwen17-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    root = args.repo_root.resolve()
    sys.path[:0] = [
        str(root),
        str(root / "scripts" / "experiments" / "llama_lora"),
        str(root / "scripts" / "experiments" / "compare_qwen32b"),
    ]
    from data_utils import build_sft_examples_from_ls
    from evaluate import _pred_pack_from_strings, _to_eval_pack
    from evaluation.src.easy_eval import evaluate_entities
    from pre_struct.kv_ner.evaluate import _strip_edge_chars_limited

    examples = build_sft_examples_from_ls(
        str(args.train),
        skip_empty=False,
        drop_unlabeled=False,
    )
    seen: set[str] = set()
    for example in examples:
        try:
            completion = json.loads(example["completion"])
            seen.update(str(key) for key in completion)
        except Exception:
            continue

    manifest = read_jsonl(args.manifest)
    ids = [str(row["sample_id"]) for row in manifest]
    gold = {str(row["report_index"]): row for row in read_jsonl(args.gold)}
    if set(ids) != set(gold):
        raise RuntimeError("manifest and gold IDs differ")

    unseen_occurrences: list[dict[str, str]] = []
    unseen_keys: set[str] = set()
    unseen_reports: set[str] = set()
    for sample_id in ids:
        for key in (gold[sample_id].get("spans") or {}):
            surface = str(key)
            if surface not in seen:
                unseen_keys.add(surface)
                unseen_reports.add(sample_id)
                unseen_occurrences.append(
                    {
                        "sample_id": sample_id,
                        "surface_key": surface,
                        "surface_key_sha256": hashlib.sha256(surface.encode()).hexdigest(),
                    }
                )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "unseen_surface_manifest.jsonl").open("w", encoding="utf-8") as handle:
        for row in unseen_occurrences:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    with (args.output_dir / "unseen_surface_manifest.safe.jsonl").open("w", encoding="utf-8") as handle:
        for row in unseen_occurrences:
            handle.write(
                json.dumps(
                    {
                        "sample_id_sha256": hashlib.sha256(row["sample_id"].encode()).hexdigest(),
                        "surface_key_sha256": row["surface_key_sha256"],
                    },
                    sort_keys=True,
                )
                + "\n"
            )

    model_files = {
        "BERT-BiLSTM-CRF-9010": args.bert_predictions,
        "Qwen3-0.6B-LoRA-9010": args.qwen06_predictions,
        "Qwen3-1.7B-LoRA-9010": args.qwen17_predictions,
    }
    summaries: dict[str, Any] = {}
    for model_id, prediction_path in model_files.items():
        predictions = {
            str(row["sample_id"]): row.get("pred") or {}
            for row in read_jsonl(prediction_path)
        }
        y_true: list[dict[str, Any]] = []
        y_true_edge: list[dict[str, Any]] = []
        y_pred: list[dict[str, Any]] = []
        y_pred_edge: list[dict[str, Any]] = []
        missing_prediction_rows = 0
        for sample_id in ids:
            spans = gold[sample_id].get("spans") or {}
            subset = {key: value for key, value in spans.items() if str(key) not in seen}
            if not subset:
                continue
            ref_keys = list(subset)
            raw_pred = predictions.get(sample_id)
            if raw_pred is None:
                raw_pred = {}
                missing_prediction_rows += 1
            subset_pred = {key: value for key, value in raw_pred.items() if key in subset}
            base_text = gold[sample_id].get("report") or ""
            y_true.append(_to_eval_pack(subset))
            y_true_edge.append(_to_eval_pack(edge3(subset, _strip_edge_chars_limited)))
            y_pred.append(_pred_pack_from_strings(subset_pred, ref_keys, base_text=base_text))
            y_pred_edge.append(
                _pred_pack_from_strings(
                    edge3(subset_pred, _strip_edge_chars_limited),
                    ref_keys,
                    base_text=base_text,
                )
            )

        exact = evaluate_entities(
            y_true,
            y_pred,
            mode="semi_structured",
            matching_method="text",
            text_match_mode="exact",
        )
        edge = evaluate_entities(
            y_true_edge,
            y_pred_edge,
            mode="semi_structured",
            matching_method="text",
            text_match_mode="exact",
        )
        overlap = evaluate_entities(
            y_true,
            y_pred,
            mode="semi_structured",
            matching_method="text",
            text_match_mode="overlap",
        )
        summaries[model_id] = {
            "prediction_path": str(prediction_path),
            "prediction_sha256": sha256(prediction_path),
            "evaluated_reports": len(y_true),
            "missing_prediction_rows": missing_prediction_rows,
            "metrics": {
                "Exact": metric(exact),
                "Edge-3 tolerant": metric(edge),
                "Overlap": metric(overlap),
            },
        }

    summary = {
        "definition": "surface key string absent from train_9010 annotations; not an unseen canonical semantic category",
        "aggregation": "pooled_micro",
        "align_mode": "gold-key-conditioned",
        "n_train_surface_keys": len(seen),
        "n_unseen_surface_key_instances": len(unseen_occurrences),
        "n_unique_unseen_surface_keys": len(unseen_keys),
        "n_reports_with_unseen_surface_keys": len(unseen_reports),
        "low_power": len(unseen_occurrences) < 30,
        "effective_sample_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "models": summaries,
    }
    (args.output_dir / "d2_unseen_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    metadata = {
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "repo_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "inputs": {
            "train": {"path": str(args.train), "sha256": sha256(args.train)},
            "manifest": {"path": str(args.manifest), "sha256": sha256(args.manifest)},
            "gold": {"path": str(args.gold), "sha256": sha256(args.gold)},
        },
    }
    (args.output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "n_train_surface_keys": summary["n_train_surface_keys"],
                "n_unseen_surface_key_instances": summary["n_unseen_surface_key_instances"],
                "n_unique_unseen_surface_keys": summary["n_unique_unseen_surface_keys"],
                "n_reports_with_unseen_surface_keys": summary["n_reports_with_unseen_surface_keys"],
                "low_power": summary["low_power"],
                "effective_sample_ids_sha256": summary["effective_sample_ids_sha256"],
                "models": {
                    model: {
                        "evaluated_reports": values["evaluated_reports"],
                        "missing_prediction_rows": values["missing_prediction_rows"],
                        "metrics": values["metrics"],
                    }
                    for model, values in summaries.items()
                },
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
