#!/usr/bin/env python3
"""Render review-safe C0 aggregate results as Markdown and LaTeX tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


TOPS = (10, 20, 50, 80, 90, 95, 100)
METRICS = ("Exact", "Edge-3 tolerant", "Overlap")


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _validate(summary: dict) -> None:
    if summary.get("protocol_id") != "C0-A-HIST849-v1":
        raise ValueError("unexpected protocol")
    if int(summary.get("dev_rows", 0)) != 849:
        raise ValueError("expected 849 development rows")
    if set(summary.get("tops", {})) != {str(n) for n in TOPS}:
        raise ValueError("summary does not contain all seven Top-N results")
    for n in TOPS:
        row = summary["tops"][str(n)]
        if row["samples"] != 849 or row["inventory_gate_violations"] != 0:
            raise ValueError(f"Top-{n} failed sample/gate validation")
        for metric in METRICS:
            if abs(float(row["recall_decomposition"][metric]["residual"])) > 1e-12:
                raise ValueError(f"Top-{n} failed {metric} recall identity")


def _latex_table(summary: dict, metric: str, label: str, caption: str) -> str:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Inventory & Coverage & \multicolumn{3}{c}{Conditional} & \multicolumn{3}{c}{End-to-end} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r" &  & P & R & F1 & P & R & F1 \\",
        r"\midrule",
    ]
    for n in TOPS:
        row = summary["tops"][str(n)]
        cond = row["conditional_metrics"][metric]
        end = row["end_to_end_metrics"][metric]
        lines.append(
            "Top-{n} & {cov} & {cp} & {cr} & {cf} & {ep} & {er} & {ef} \\\\".format(
                n=n,
                cov=_fmt(row["instance_coverage"]),
                cp=_fmt(cond["precision"]),
                cr=_fmt(cond["recall"]),
                cf=_fmt(cond["f1"]),
                ep=_fmt(end["precision"]),
                er=_fmt(end["recall"]),
                ef=_fmt(end["f1"]),
            )
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    return "\n".join(lines)


def _markdown(summary: dict) -> str:
    lines = [
        "# C0-A-HIST849-v1 aggregate results",
        "",
        "All values are pooled-micro on the same 849-report development manifest.",
        "Full predictions remain on H200; this file contains aggregate metrics only.",
        "",
    ]
    for metric in METRICS:
        lines.extend(
            [
                f"## {metric}",
                "",
                "| Inventory | Coverage | Cond P | Cond R | Cond F1 | E2E P | E2E R | E2E F1 |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for n in TOPS:
            row = summary["tops"][str(n)]
            cond = row["conditional_metrics"][metric]
            end = row["end_to_end_metrics"][metric]
            lines.append(
                f"| Top-{n} | {_fmt(row['instance_coverage'])} | "
                f"{_fmt(cond['precision'])} | {_fmt(cond['recall'])} | {_fmt(cond['f1'])} | "
                f"{_fmt(end['precision'])} | {_fmt(end['recall'])} | {_fmt(end['f1'])} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    _validate(summary)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "c0_results_table.md").write_text(_markdown(summary), encoding="utf-8")
    (args.out_dir / "c0_table_exact.tex").write_text(
        _latex_table(
            summary,
            "Exact",
            "tab:chinese-coverage-exact",
            "Chinese inventory coverage and pooled-micro Exact extraction under "
            "the frozen C0-A-HIST849-v1 protocol.",
        ),
        encoding="utf-8",
    )
    (args.out_dir / "c0_table_edge3.tex").write_text(
        _latex_table(
            summary,
            "Edge-3 tolerant",
            "tab:chinese-coverage-edge3",
            "Boundary-tolerant Chinese coverage results under the frozen "
            "C0-A-HIST849-v1 protocol.",
        ),
        encoding="utf-8",
    )
    (args.out_dir / "c0_table_overlap.tex").write_text(
        _latex_table(
            summary,
            "Overlap",
            "tab:chinese-coverage-overlap",
            "Diagnostic text-overlap Chinese coverage results under the frozen "
            "C0-A-HIST849-v1 protocol.",
        ),
        encoding="utf-8",
    )
    print(args.out_dir)


if __name__ == "__main__":
    main()
