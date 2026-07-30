#!/usr/bin/env python3
"""Evaluate BERT and Qwen predictions with one pooled-micro C1 protocol."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _edge3(value: Any, fn: Any) -> Any:
    if isinstance(value, str):
        result = fn(value, max_remove=3)
        return result[0] if isinstance(result, tuple) else result
    if isinstance(value, list):
        return [_edge3(x, fn) for x in value]
    if isinstance(value, dict):
        return {k: _edge3(v, fn) for k, v in value.items()}
    return value


def _metrics(result: dict[str, Any]) -> dict[str, Any]:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gold", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--kind", choices=("bert", "qwen"), required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    root = args.repo_root.resolve()
    sys.path[:0] = [str(root), str(root / "scripts" / "experiments" / "compare_qwen32b")]
    from evaluate import _normalize_text_for_eval, _pred_pack_from_strings, _to_eval_pack  # type: ignore
    from evaluation.src.easy_eval import evaluate_entities  # type: ignore
    from pre_struct.kv_ner.evaluate import _strip_edge_chars_limited  # type: ignore

    manifest = _read_jsonl(args.manifest)
    ids = [str(x["sample_id"]) for x in manifest]
    source_task_to_sample = {str(x["source_task_id"]): str(x["sample_id"]) for x in manifest}
    gold = {str(x["report_index"]): x for x in _read_jsonl(args.gold)}
    if set(ids) != set(gold):
        raise RuntimeError("manifest and gold report IDs differ")

    raw_by_id: dict[str, dict[str, Any]] = {}
    if args.kind == "bert":
        payload = json.loads(args.predictions.read_text(encoding="utf-8"))
        rows = payload.get("results", payload) if isinstance(payload, dict) else payload
        for row in rows:
            task_id = str(row.get("task_id") or row.get("report_index") or row.get("id") or "")
            sample_id = source_task_to_sample.get(task_id)
            if sample_id:
                raw_by_id[sample_id] = {"pred": row.get("structured") or {}, "parse_status": "not_applicable"}
    else:
        for row in _read_jsonl(args.predictions):
            sample_id = str(row.get("report_index") or "")
            if sample_id in gold:
                pred = row.get("pred")
                status = "ok" if isinstance(pred, dict) else "parse_failure"
                raw_by_id[sample_id] = {"pred": pred if isinstance(pred, dict) else {}, "parse_status": status}

    normalized: list[dict[str, Any]] = []
    y_true: list[dict[str, Any]] = []
    y_pred_exact: list[dict[str, Any]] = []
    y_pred_edge3: list[dict[str, Any]] = []
    extras_total = 0
    missing = 0
    parse_failures = 0
    for sample_id in ids:
        gold_row = gold[sample_id]
        gold_map = gold_row.get("spans") or {}
        raw = raw_by_id.get(sample_id)
        if raw is None:
            raw = {"pred": {}, "parse_status": "missing_prediction"}
            missing += 1
        if raw["parse_status"] == "parse_failure":
            parse_failures += 1
        pred_map = raw["pred"] if isinstance(raw["pred"], dict) else {}
        ref_keys = list(gold_map)
        extra_keys = sorted(str(k) for k in pred_map if k not in gold_map)
        extras_total += len(extra_keys)
        # Oracle-key-conditioned extraction: non-gold keys are logged but removed
        # before every metric. They therefore do not count as false positives.
        conditioned = {str(k): v for k, v in pred_map.items() if k in gold_map}
        normalized.append(
            {
                "sample_id": sample_id,
                "model_id": args.model_id,
                "parse_status": raw["parse_status"],
                "extra_predicted_keys_filtered": extra_keys,
                "pred": conditioned,
            }
        )
        y_true.append(_to_eval_pack(gold_map))
        y_pred_exact.append(_pred_pack_from_strings(conditioned, ref_keys, base_text=gold_row.get("report") or ""))
        y_pred_edge3.append(
            _pred_pack_from_strings(
                _edge3(conditioned, _strip_edge_chars_limited), ref_keys, base_text=gold_row.get("report") or ""
            )
        )

    exact = evaluate_entities(y_true, y_pred_exact, mode="semi_structured", matching_method="text", text_match_mode="exact")
    y_true_edge3 = [_to_eval_pack(_edge3(gold[x].get("spans") or {}, _strip_edge_chars_limited)) for x in ids]
    edge3 = evaluate_entities(y_true_edge3, y_pred_edge3, mode="semi_structured", matching_method="text", text_match_mode="exact")
    overlap = evaluate_entities(y_true, y_pred_exact, mode="semi_structured", matching_method="text", text_match_mode="overlap")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.normalized.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in normalized), encoding="utf-8"
    )
    summary = {
        "model_id": args.model_id,
        "aggregation": "pooled_micro",
        "actual_evaluation_samples": len(ids),
        "effective_sample_ids_sha256": __import__("hashlib").sha256("\n".join(ids).encode()).hexdigest(),
        "align_mode": "semi_structured text matching; gold key names define the oracle-key-conditioned key set",
        "normalization": "shared evaluator _normalize_text_for_eval; Edge-3 additionally trims up to three boundary characters before exact matching",
        "extra_predicted_key_policy": "filtered before scoring and not counted as false positives; count retained as diagnostic because this is oracle-key-conditioned extraction",
        "qwen_parse_failure_policy": "an unparsable Qwen prediction becomes an empty prediction for that same manifest sample; it is never excluded",
        "diagnostics": {"missing_predictions": missing, "qwen_parse_failures": parse_failures, "extra_predicted_keys_filtered": extras_total},
        "metrics": {"Exact": _metrics(exact), "Edge-3 tolerant": _metrics(edge3), "Overlap": _metrics(overlap)},
    }
    (out / "evaluation_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
