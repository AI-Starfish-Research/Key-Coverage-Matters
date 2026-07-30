#!/usr/bin/env python3
"""Native KV-NER inference plus pooled-micro evaluation for C3."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def metrics(result: dict[str, Any]) -> dict[str, Any]:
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


def edge3(value: Any, fn: Any) -> Any:
    if isinstance(value, str):
        result = fn(value, max_remove=3)
        return result[0] if isinstance(result, tuple) else result
    if isinstance(value, list):
        return [edge3(item, fn) for item in value]
    if isinstance(value, dict):
        return {key: edge3(item, fn) for key, item in value.items()}
    return value


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--test-data", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cer-target", type=float, required=True)
    args = parser.parse_args()

    root = args.repo_root.resolve()
    sys.path.insert(0, str(root))

    import torch
    from transformers import AutoTokenizer

    from evaluation.src.easy_eval import evaluate_entities
    from pre_struct.kv_ner import config_io
    from pre_struct.kv_ner.data_utils import build_bio_label_list
    from pre_struct.kv_ner.evaluate import (
        _build_tokenizer,
        _collect_tokenizer_kwargs,
        _is_valid_span,
        _normalize_key_name,
        _strip_edge_chars_limited,
        _to_eval_pack,
        assemble_key_value_pairs,
        predict_entities,
        set_seed,
    )
    from pre_struct.kv_ner.modeling import BertCrfTokenClassifier

    set_seed(args.seed)
    manifest = read_jsonl(args.manifest)
    ordered_ids = [str(row["sample_id"]) for row in manifest]
    rows = {str(row["report_index"]): row for row in read_jsonl(args.test_data)}
    if set(ordered_ids) != set(rows):
        raise RuntimeError("C1 manifest IDs and corrupted test-data IDs differ")

    cfg = config_io.load_config(str(args.config))
    labels = build_bio_label_list(config_io.label_map_from(cfg))
    id2label = {index: label for index, label in enumerate(labels)}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BertCrfTokenClassifier.from_pretrained(str(args.model_dir)).to(device)
    model.eval()

    tokenizer_path = args.model_dir / "tokenizer"
    tokenizer = None
    if tokenizer_path.exists():
        try:
            tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
        except Exception:
            tokenizer = None
    if tokenizer is None:
        tokenizer = _build_tokenizer(
            config_io.tokenizer_name_from(cfg),
            _collect_tokenizer_kwargs(cfg),
        )

    max_seq_length = config_io.max_seq_length(cfg)
    chunk_size = int(cfg.get("chunk_size", 450))
    chunk_overlap = int(cfg.get("chunk_overlap", 50))
    default_adjust_chars = " \t\u3000:：,，.;；。()（）[]【】{}<>%％-—–/\\"

    y_true: list[dict[str, Any]] = []
    y_true_edge3: list[dict[str, Any]] = []
    y_pred: list[dict[str, Any]] = []
    y_pred_edge3: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    extra_keys_total = 0

    for sample_id in ordered_ids:
        item = rows[sample_id]
        text = str(item.get("report") or "")
        gold_raw = item.get("spans") or {}
        gold_valid = {
            str(key): {
                "start": int(value.get("start", -1)),
                "end": int(value.get("end", -1)),
                "text": str(value.get("text", "")).strip(),
            }
            for key, value in gold_raw.items()
            if isinstance(value, dict) and _is_valid_span(value)
        }
        pred_pairs: dict[str, Any] = {}
        status = "ok"
        try:
            entities = predict_entities(
                model=model,
                tokenizer=tokenizer,
                text=text,
                id2label=id2label,
                device=device,
                max_seq_length=max_seq_length,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                merge_adjacent_gap=int(cfg.get("merge_adjacent_gap", 2)),
                adjust_boundaries=bool(cfg.get("adjust_boundaries", True)),
                adjust_max_shift=int(cfg.get("adjust_max_shift", 1)),
                adjust_chars=str(cfg.get("adjust_chars", default_adjust_chars)),
            )
            pred_pairs = assemble_key_value_pairs(
                entities,
                text,
                value_attach_window=int(cfg.get("value_attach_window", 50)),
                value_same_line_only=bool(cfg.get("value_same_line_only", True)),
                value_crossline_fallback_len=2,
                bridge_noise_max_chars=2,
                keep_orphan_values=True,
                orphan_key_name="无键名",
            )
        except Exception as exc:
            status = f"inference_error:{type(exc).__name__}"
            invalid.append({"sample_id": sample_id, "reason": status})

        gold_norm = {_normalize_key_name(key): (key, value) for key, value in gold_valid.items()}
        pred_norm: dict[str, tuple[str, Any]] = {}
        for key, value in pred_pairs.items():
            pred_norm.setdefault(_normalize_key_name(key), (str(key), value))
        conditioned: dict[str, Any] = {}
        for normalized_key, (gold_key, _) in gold_norm.items():
            if normalized_key in pred_norm:
                conditioned[gold_key] = pred_norm[normalized_key][1]
        extra_keys = sorted(key for key in pred_norm if key not in gold_norm)
        extra_keys_total += len(extra_keys)

        y_true.append(_to_eval_pack(gold_valid))
        y_true_edge3.append(_to_eval_pack(edge3(gold_valid, _strip_edge_chars_limited)))
        y_pred.append(_to_eval_pack(conditioned))
        y_pred_edge3.append(_to_eval_pack(edge3(conditioned, _strip_edge_chars_limited)))
        predictions.append(
            {
                "sample_id": sample_id,
                "model_id": "BERT-BiLSTM-CRF-9010",
                "parse_status": status,
                "extra_predicted_keys_filtered": len(extra_keys),
                "pred": conditioned,
            }
        )

    exact = evaluate_entities(
        y_true,
        y_pred,
        mode="semi_structured",
        matching_method="text",
        text_match_mode="exact",
    )
    edge = evaluate_entities(
        y_true_edge3,
        y_pred_edge3,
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

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(predictions, args.output_dir / "predictions.native.jsonl")
    write_jsonl(invalid, args.output_dir / "invalid_samples.jsonl")
    summary = {
        "model_id": "BERT-BiLSTM-CRF-9010",
        "checkpoint": str(args.model_dir.resolve()),
        "inference_path": "native pre_struct.kv_ner.evaluate predict_entities plus assemble_key_value_pairs",
        "aggregation": "pooled_micro",
        "align_mode": "gold-key-conditioned; normalized gold key names define the scored set",
        "normalization": "native _to_eval_pack; Edge-3 trims up to three boundary characters",
        "extra_predicted_key_policy": "filtered before scoring",
        "extra_predicted_keys_filtered": extra_keys_total,
        "actual_evaluation_samples": len(ordered_ids),
        "invalid_samples": len(invalid),
        "effective_sample_ids_sha256": hashlib.sha256(
            "\n".join(ordered_ids).encode()
        ).hexdigest(),
        "seed": args.seed,
        "cer_target_pct": args.cer_target,
        "metrics": {
            "Exact": metrics(exact),
            "Edge-3 tolerant": metrics(edge),
            "Overlap": metrics(overlap),
        },
    }
    (args.output_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
