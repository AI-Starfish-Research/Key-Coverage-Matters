#!/usr/bin/env python3
"""Run the frozen C0 historical EBQA coverage protocol on an isolated host.

Clinical text and full predictions stay on the execution host.  The script
prints only progress counts and writes a separate review-safe aggregate
summary without report text, identifiers, gold values, or predicted values.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import string
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


PROTOCOL_ID = "C0-A-HIST849-v1"
DEFAULT_TOPS = (10, 20, 50, 80, 90, 95, 100)
EDGE_STRIP_CHARS = (
    set(string.whitespace)
    | set("。，、；：？！,.!?;:()（）[]【】{}<>「」『』\"'…—-_/\\")
    | {"\u3000"}
)
TRAILING_PUNCT = set(" \t\u3000\r\n。，、；：？！,.;:?![]【】()（）「」『』\"'…—")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_sha256(payload: Any) -> str:
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _valid_span(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    try:
        return (
            int(value.get("start", -1)) >= 0
            and int(value.get("end", -1)) > int(value.get("start", -1))
            and bool(str(value.get("text", "")).strip())
        )
    except (TypeError, ValueError):
        return False


def _strip_trailing_punct(text: str) -> str:
    original = text
    while text and text[0] in TRAILING_PUNCT:
        text = text[1:]
    while text and text[-1] in TRAILING_PUNCT:
        text = text[:-1]
    return text or original


def _normalize_text(text: str) -> str:
    text = _strip_trailing_punct(str(text or "").strip())
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("—", "-").replace("–", "-").replace("\u3000", " ")
    text = re.sub(r"^\s+|\s+$", "", text)
    edge_punct = "。，、；:;,:()[]{}<>"
    left = 0
    right = len(text)
    while left < right and text[left] in edge_punct:
        left += 1
    while right > left and text[right - 1] in edge_punct:
        right -= 1
    return text[left:right]


def _edge3(text: str) -> str:
    left = 0
    right = len(text)
    removed = 0
    while left < right and removed < 3 and text[left] in EDGE_STRIP_CHARS:
        left += 1
        removed += 1
    while left < right and removed < 3 and text[right - 1] in EDGE_STRIP_CHARS:
        right -= 1
        removed += 1
    return _normalize_text(text[left:right])


def _exact(gold: str, pred: str) -> bool:
    return _normalize_text(gold) == _normalize_text(pred)


def _edge3_exact(gold: str, pred: str) -> bool:
    return _edge3(gold) == _edge3(pred)


def _overlap(gold: str, pred: str) -> bool:
    gold_n = _normalize_text(gold)
    pred_n = _normalize_text(pred)
    return bool(gold_n and pred_n and (gold_n in pred_n or pred_n in gold_n))


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, gold: Any, pred: Any, matcher: Callable[[str, str], bool]) -> None:
        gold_ok = _valid_span(gold)
        pred_ok = _valid_span(pred)
        matched = gold_ok and pred_ok and matcher(str(gold["text"]), str(pred["text"]))
        if matched:
            self.tp += 1
        else:
            if pred_ok:
                self.fp += 1
            if gold_ok:
                self.fn += 1

    def as_metrics(self) -> dict[str, Any]:
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        recall = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "true_positives": self.tp,
            "false_positives": self.fp,
            "false_negatives": self.fn,
            "precision": round(precision, 8),
            "recall": round(recall, 8),
            "f1": round(f1, 8),
        }


def _safe_predict(
    ebqa: Any,
    cfg: Any,
    model: Any,
    collate: Any,
    report_title: str,
    report_text: str,
) -> dict[str, dict[str, Any]]:
    """Historical predict_one without debug text or per-report logging."""
    struct_path, used_keys = ebqa._make_struct_override(report_title, cfg)
    try:
        dataset = ebqa._build_single_ds(cfg, report_title, report_text, struct_path)
    finally:
        try:
            os.unlink(struct_path)
        except OSError:
            pass

    used_keys = ebqa._dedup_keep_order(used_keys)
    raw = model.predict(
        dataset=dataset,
        data_collator=collate,
        batch_size=cfg.batch_size,
        enable_no_answer=cfg.enable_no_answer,
        null_threshold=cfg.null_threshold,
        null_agg=str(cfg.null_agg or "mean"),
        debug_print=False,
    )
    full = dataset.records[0].get("report", "") if getattr(dataset, "records", None) else ""
    out: dict[str, dict[str, Any]] = {}
    for item in raw:
        key = str(item.get("question_key") or "")
        if key not in used_keys:
            continue
        start = int(item.get("start_char", -1))
        end = int(item.get("end_char", -1))
        text = str(item.get("text", "") or "")
        if not text and start >= 0 and end > start and full:
            text = full[start:end]
        out[key] = {"text": text, "start": start, "end": end}
    return out


def _build_cfg(ebqa: Any, source_cfg: dict[str, Any], package_root: Path, top: int, tokenizer: Path) -> Any:
    pred = source_cfg["predict"]
    cfg = ebqa.PredictConfig(
        report_struct_path=str(
            package_root / "pre_struct/ebqa/experiments/coverage_topk" / f"keys_struct.top{top}.json"
        ),
        tokenizer_name=str(tokenizer),
        model_dir=str(package_root / "runs" / f"top{top}" / "best"),
    )
    cfg.max_seq_len = int(source_cfg["max_seq_len"])
    cfg.max_tokens_ctx = int(source_cfg["max_tokens_ctx"])
    cfg.max_answer_len = int(source_cfg.get("max_answer_len", 1000))
    cfg.chunk_mode = str(source_cfg["chunk_mode"])
    cfg.batch_size = int(pred["batch_size"])
    cfg.enable_no_answer = bool(pred["enable_no_answer"])
    cfg.null_threshold = float(pred["null_threshold"])
    cfg.null_agg = str(pred["null_agg"])
    cfg.use_question_templates = bool(pred.get("use_question_templates", True))
    return cfg


def _score(
    rows: list[dict[str, Any]],
    predictions: dict[int, dict[str, Any]],
    inventories: dict[str, set[str]],
) -> dict[str, Any]:
    matchers: dict[str, Callable[[str, str], bool]] = {
        "Exact": _exact,
        "Edge-3 tolerant": _edge3_exact,
        "Overlap": _overlap,
    }
    conditional = {name: Counts() for name in matchers}
    end_to_end = {name: Counts() for name in matchers}
    total_gold = 0
    covered_gold = 0
    accepted_predictions = 0
    gate_violations = 0

    for line_index, row in enumerate(rows):
        title = str(row.get("report_title", ""))
        inventory = inventories.get(title, set())
        gold = row.get("spans") if isinstance(row.get("spans"), dict) else {}
        pred = predictions[line_index]
        valid_gold_keys = {str(k) for k, v in gold.items() if _valid_span(v)}
        valid_pred_keys = {str(k) for k, v in pred.items() if _valid_span(v)}
        violations = set(pred) - inventory
        gate_violations += len(violations)
        if violations:
            raise RuntimeError(f"inventory gate violation at line_index={line_index}, count={len(violations)}")

        total_gold += len(valid_gold_keys)
        covered_gold += len(valid_gold_keys & inventory)
        accepted_predictions += len(valid_pred_keys)

        for key in inventory:
            gold_value = gold.get(key)
            pred_value = pred.get(key)
            for name, matcher in matchers.items():
                conditional[name].add(gold_value, pred_value, matcher)

        for key in valid_gold_keys | valid_pred_keys:
            gold_value = gold.get(key)
            pred_value = pred.get(key)
            for name, matcher in matchers.items():
                end_to_end[name].add(gold_value, pred_value, matcher)

    coverage = covered_gold / total_gold if total_gold else 0.0
    conditional_metrics = {name: counts.as_metrics() for name, counts in conditional.items()}
    end_metrics = {name: counts.as_metrics() for name, counts in end_to_end.items()}
    identities: dict[str, Any] = {}
    for name in matchers:
        cond_counts = conditional[name]
        end_counts = end_to_end[name]
        cond_r = (
            cond_counts.tp / (cond_counts.tp + cond_counts.fn)
            if cond_counts.tp + cond_counts.fn
            else 0.0
        )
        end_r = (
            end_counts.tp / (end_counts.tp + end_counts.fn)
            if end_counts.tp + end_counts.fn
            else 0.0
        )
        residual = end_r - coverage * cond_r
        if cond_counts.tp != end_counts.tp or abs(residual) > 1e-12:
            raise RuntimeError(f"recall decomposition failed for {name}: residual={residual}")
        identities[name] = {
            "end_to_end_recall": round(end_r, 8),
            "instance_coverage_x_conditional_recall": round(coverage * cond_r, 8),
            "residual": round(residual, 12),
        }

    return {
        "gold_instances": total_gold,
        "covered_gold_instances": covered_gold,
        "instance_coverage": round(coverage, 8),
        "accepted_prediction_instances": accepted_predictions,
        "inventory_gate_violations": gate_violations,
        "conditional_metrics": conditional_metrics,
        "end_to_end_metrics": end_metrics,
        "recall_decomposition": identities,
    }


def _write_safe_manifest(rows: list[dict[str, Any]], path: Path) -> str:
    lines: list[str] = []
    for line_index, row in enumerate(rows):
        source = f"{PROTOCOL_ID}\t{line_index}\t{row.get('report_index', '')}"
        lines.append(
            json.dumps(
                {
                    "line_index": line_index,
                    "sample_id_sha256": hashlib.sha256(source.encode()).hexdigest(),
                },
                sort_keys=True,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(path, 0o600)
    return _sha256(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--bert-repo", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--tops", nargs="+", type=int, default=list(DEFAULT_TOPS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    invalid_tops = sorted(set(args.tops) - set(DEFAULT_TOPS))
    if invalid_tops:
        raise SystemExit(f"unsupported Top-N values: {invalid_tops}")

    package_root = args.package_root.resolve()
    bert_repo = args.bert_repo.resolve()
    output_root = (args.output_root / args.run_id).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    os.chmod(output_root, 0o700)
    tmp_dir = output_root / "tmp"
    tmp_dir.mkdir(exist_ok=True)
    os.chmod(tmp_dir, 0o700)
    os.environ["TMPDIR"] = str(tmp_dir)
    tempfile.tempdir = str(tmp_dir)

    sys.path.insert(0, str(package_root))
    from pre_struct.ebqa import test_ebqa as ebqa  # type: ignore

    dev_path = (
        package_root
        / "pre_struct/ebqa/experiments/coverage_topk/value_qa_dev_all.jsonl"
    )
    rows = _read_jsonl(dev_path)
    if len(rows) != 849:
        raise RuntimeError(f"frozen dev row count mismatch: expected 849, got {len(rows)}")
    if args.limit:
        rows = rows[: args.limit]

    safe_manifest = output_root / "manifest.safe.jsonl"
    safe_manifest_sha = _write_safe_manifest(rows, safe_manifest)
    report_type_counts = Counter(str(row.get("report_title", "")) for row in rows)
    historical_inference_path = package_root / "pre_struct/ebqa/test_ebqa.py"
    historical_evaluator_path = package_root / "pre_struct/ebqa/evaluate.py"
    edge3_source_path = bert_repo / "pre_struct/kv_ner/evaluate.py"
    run_summary: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "run_id": args.run_id,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "aggregation": "pooled_micro",
        "alignment": "key-aware union alignment; one evaluation unit per report-key pair",
        "inventory_gate": "EBQA queries only keys in the per-title Top-N inventory; any returned key outside it aborts",
        "dev_rows": len(rows),
        "is_smoke_test": bool(args.limit),
        "dev_sha256": _sha256(dev_path),
        "safe_manifest_sha256": safe_manifest_sha,
        "runner_sha256": _sha256(Path(__file__).resolve()),
        "historical_inference_sha256": _sha256(historical_inference_path),
        "historical_evaluator_sha256": _sha256(historical_evaluator_path),
        "edge3_reference_sha256": _sha256(edge3_source_path),
        "report_type_counts": dict(sorted(report_type_counts.items())),
        "text_handling": "clinical text and full predictions remain on H200; only this aggregate summary is review-safe",
        "tops": {},
    }

    import torch

    for top in args.tops:
        started = time.monotonic()
        top_dir = output_root / f"top{top}"
        top_dir.mkdir(exist_ok=True)
        os.chmod(top_dir, 0o700)
        source_cfg_path = package_root / "configs/topk" / f"ebqa_config.top{top}.json"
        source_cfg = json.loads(source_cfg_path.read_text(encoding="utf-8"))
        inventory_path = (
            package_root
            / "pre_struct/ebqa/experiments/coverage_topk"
            / f"keys_struct.top{top}.json"
        )
        inventory_raw = json.loads(inventory_path.read_text(encoding="utf-8"))
        inventories = {str(title): {str(k) for k in keys} for title, keys in inventory_raw.items()}
        cfg = _build_cfg(ebqa, source_cfg, package_root, top, args.tokenizer.resolve())
        resolved_cfg = {
            "protocol_id": PROTOCOL_ID,
            "top_n": top,
            "report_struct_path": cfg.report_struct_path,
            "tokenizer_name": cfg.tokenizer_name,
            "model_dir": cfg.model_dir,
            "max_seq_len": cfg.max_seq_len,
            "max_tokens_ctx": cfg.max_tokens_ctx,
            "max_answer_len": cfg.max_answer_len,
            "chunk_mode": cfg.chunk_mode,
            "batch_size": cfg.batch_size,
            "enable_no_answer": cfg.enable_no_answer,
            "null_threshold": cfg.null_threshold,
            "null_agg": cfg.null_agg,
            "use_question_templates": cfg.use_question_templates,
        }
        resolved_cfg_path = top_dir / "resolved_config.json"
        resolved_cfg_path.write_text(
            json.dumps(resolved_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.chmod(resolved_cfg_path, 0o600)

        partial_path = top_dir / "predictions.partial.jsonl"
        final_path = top_dir / "predictions.jsonl"
        done: dict[int, dict[str, Any]] = {}
        resume_path = partial_path if partial_path.exists() else final_path
        if not args.no_resume and resume_path.exists():
            for item in _read_jsonl(resume_path):
                done[int(item["line_index"])] = item["pred"]
        if final_path.exists() and len(done) != len(rows):
            raise RuntimeError(f"incomplete final prediction file for Top-{top}")

        if len(done) < len(rows):
            model, collate, _ = ebqa.load_ebqa(cfg)
            torch.cuda.reset_peak_memory_stats()
            mode = "a" if done else "w"
            with partial_path.open(mode, encoding="utf-8") as f:
                os.chmod(partial_path, 0o600)
                for line_index, row in enumerate(rows):
                    if line_index in done:
                        continue
                    pred = _safe_predict(
                        ebqa,
                        cfg,
                        model,
                        collate,
                        str(row.get("report_title", "")),
                        str(row.get("report", "")),
                    )
                    payload = {
                        "line_index": line_index,
                        "report_index": row.get("report_index"),
                        "report_title": row.get("report_title"),
                        "pred": pred,
                    }
                    f.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    f.flush()
                    done[line_index] = pred
                    if (line_index + 1) % 25 == 0 or line_index + 1 == len(rows):
                        print(f"[{PROTOCOL_ID}] Top-{top}: {line_index + 1}/{len(rows)}", flush=True)
            peak_gpu_bytes = int(torch.cuda.max_memory_allocated())
            del model, collate
            gc.collect()
            torch.cuda.empty_cache()
            os.replace(partial_path, final_path)
        else:
            peak_gpu_bytes = 0

        if len(done) != len(rows):
            raise RuntimeError(f"prediction count mismatch for Top-{top}: {len(done)} != {len(rows)}")
        score = _score(rows, done, inventories)
        top_summary = {
            "top_n": top,
            "samples": len(rows),
            "inventory_report_types": len(inventories),
            "inventory_entries": sum(len(keys) for keys in inventories.values()),
            "source_config_sha256": _sha256(source_cfg_path),
            "resolved_config_sha256": _sha256(resolved_cfg_path),
            "inventory_sha256": _sha256(inventory_path),
            "checkpoint_model_sha256": _sha256(Path(cfg.model_dir) / "model.safetensors"),
            "predictions_sha256": _sha256(final_path),
            "prediction_file_h200_only": str(final_path),
            "runtime_seconds": round(time.monotonic() - started, 3),
            "peak_torch_cuda_memory_bytes": peak_gpu_bytes,
            **score,
        }
        top_summary_path = top_dir / "summary.safe.json"
        top_summary_path.write_text(
            json.dumps(top_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        os.chmod(top_summary_path, 0o600)
        run_summary["tops"][str(top)] = top_summary

    run_summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    run_summary["summary_payload_sha256"] = _json_sha256(run_summary)
    summary_path = output_root / "summary.safe.json"
    summary_path.write_text(json.dumps(run_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    os.chmod(summary_path, 0o600)
    print(
        json.dumps(
            {
                "protocol_id": PROTOCOL_ID,
                "run_id": args.run_id,
                "status": "completed",
                "tops": args.tops,
                "summary": str(summary_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
