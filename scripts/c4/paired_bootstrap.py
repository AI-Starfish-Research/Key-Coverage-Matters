#!/usr/bin/env python3
"""Aggregate-only paired bootstrap for the TCGA three-arm QA experiment.

The input prediction JSONL remains on the execution host.  This script writes
only case identifiers, hashes, coverage flags, and aggregate accuracy/paired
bootstrap statistics; it never serializes report text, gold text, or model
outputs into its own artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


ARMS = ("TEXT_only", "STRUCT_only", "TEXT_plus_STRUCT")


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _bootstrap_mean(flags, rng, n_boot: int, batch_size: int = 100):
    import numpy as np

    flags = np.asarray(flags, dtype=np.float64)
    n = len(flags)
    values = []
    for start in range(0, n_boot, batch_size):
        size = min(batch_size, n_boot - start)
        idx = rng.integers(0, n, size=(size, n))
        values.append(flags[idx].mean(axis=1))
    return np.concatenate(values)


def _interval(samples):
    import numpy as np

    return [round(float(x), 6) for x in np.quantile(samples, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    args = parser.parse_args()

    rows: dict[tuple[str, str], dict[str, dict[str, Any]]] = defaultdict(dict)
    total_rows = 0
    with args.preds.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            total_rows += 1
            arm = str(row.get("arm", ""))
            qid = str(row.get("qid", ""))
            bcr = str(row.get("bcr", ""))
            if arm not in ARMS or not qid or not bcr:
                continue
            rows[(qid, bcr)][arm] = {
                "ok": bool(row.get("ok", True)),
                "gold": str(row.get("gold", "")),
                "pred": str(row.get("pred_norm", "")),
            }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    usable: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_qids = sorted({qid for qid, _ in rows})
    for (qid, bcr), by_arm in sorted(rows.items()):
        arms_complete = all(arm in by_arm and by_arm[arm]["ok"] for arm in ARMS)
        golds = {by_arm[arm]["gold"] for arm in ARMS if arm in by_arm}
        gold = next(iter(golds)) if len(golds) == 1 else ""
        usable_case = arms_complete and len(golds) == 1 and gold != "Unknown"
        manifest_rows.append(
            {
                "case_id": bcr,
                "qid": qid,
                "all_arms_present_and_ok": int(arms_complete),
                "gold_consistent_across_arms": int(len(golds) == 1),
                "gold_is_unknown": int(gold == "Unknown"),
                "included_in_paired_analysis": int(usable_case),
                "gold_sha256": _sha256(gold) if gold else "",
            }
        )
        if usable_case:
            usable[qid].append(
                {
                    "case_id": bcr,
                    "correct": {arm: int(by_arm[arm]["pred"] == gold) for arm in ARMS},
                }
            )

    with (args.output_dir / "case_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    import numpy as np

    paired: dict[str, Any] = {
        "input_predictions": str(args.preds),
        "input_sha256": hashlib.sha256(args.preds.read_bytes()).hexdigest(),
        "seed": args.seed,
        "n_bootstrap": args.n_bootstrap,
        "arms": list(ARMS),
        "total_prediction_rows": total_rows,
        "tasks": {},
    }
    csv_rows = []
    for task_index, qid in enumerate(all_qids):
        cases = usable[qid]
        n = len(cases)
        if not n:
            continue
        rng = np.random.default_rng(args.seed + task_index)
        flags = {arm: np.asarray([case["correct"][arm] for case in cases], dtype=np.float64) for arm in ARMS}
        boot = {arm: _bootstrap_mean(flags[arm], rng, args.n_bootstrap) for arm in ARMS}
        # Reuse one paired resample index for the primary contrast.
        rng_pair = np.random.default_rng(args.seed + 10_000 + task_index)
        delta_flags = flags["TEXT_plus_STRUCT"] - flags["TEXT_only"]
        boot_delta = _bootstrap_mean(delta_flags, rng_pair, args.n_bootstrap)
        helped = int(((flags["TEXT_plus_STRUCT"] == 1) & (flags["TEXT_only"] == 0)).sum())
        harmed = int(((flags["TEXT_plus_STRUCT"] == 0) & (flags["TEXT_only"] == 1)).sum())
        task = {
            "n_cases": n,
            "accuracy": {arm: round(float(flags[arm].mean()), 6) for arm in ARMS},
            "bootstrap_ci95": {arm: _interval(boot[arm]) for arm in ARMS},
            "paired_text_plus_struct_minus_text": {
                "point_estimate": round(float(delta_flags.mean()), 6),
                "ci95": _interval(boot_delta),
                "helped": helped,
                "harmed": harmed,
                "net_helped": helped - harmed,
            },
        }
        paired["tasks"][qid] = task
        csv_rows.append(
            {
                "qid": qid,
                "n_cases": n,
                "text_only_accuracy": task["accuracy"]["TEXT_only"],
                "text_only_ci95": json.dumps(task["bootstrap_ci95"]["TEXT_only"]),
                "struct_only_accuracy": task["accuracy"]["STRUCT_only"],
                "struct_only_ci95": json.dumps(task["bootstrap_ci95"]["STRUCT_only"]),
                "text_plus_struct_accuracy": task["accuracy"]["TEXT_plus_STRUCT"],
                "text_plus_struct_ci95": json.dumps(task["bootstrap_ci95"]["TEXT_plus_STRUCT"]),
                "paired_delta": task["paired_text_plus_struct_minus_text"]["point_estimate"],
                "paired_delta_ci95": json.dumps(task["paired_text_plus_struct_minus_text"]["ci95"]),
                "helped": helped,
                "harmed": harmed,
                "net_helped": helped - harmed,
            }
        )

    (args.output_dir / "paired_bootstrap.json").write_text(
        json.dumps(paired, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "tcga_all_tasks.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps({"tasks": list(paired["tasks"]), "output_dir": str(args.output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
