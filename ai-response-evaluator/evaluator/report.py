"""Aggregate and render evaluation results as JSON or Markdown reports."""

from __future__ import annotations

import json
import statistics
from typing import Dict, List

from evaluator.core import EvaluationResult

DIMENSIONS = ["reasoning", "factual_accuracy", "instruction_following",
              "hallucination", "completeness"]


def to_json(results: List[EvaluationResult], indent: int = 2) -> str:
    return json.dumps([r.to_dict() for r in results], indent=indent)


def summarize(results: List[EvaluationResult]) -> Dict:
    """Aggregate mean/min/max per dimension and overall across a batch."""
    summary: Dict = {"count": len(results), "dimensions": {}, "overall": {}}

    overall_scores = [r.overall_score for r in results if r.overall_score is not None]
    if overall_scores:
        summary["overall"] = {
            "mean": round(statistics.mean(overall_scores), 4),
            "min": round(min(overall_scores), 4),
            "max": round(max(overall_scores), 4),
        }

    for dim in DIMENSIONS:
        vals = [r.dimension_scores.get(dim) for r in results]
        vals = [v for v in vals if v is not None]
        if vals:
            summary["dimensions"][dim] = {
                "mean": round(statistics.mean(vals), 4),
                "min": round(min(vals), 4),
                "max": round(max(vals), 4),
                "n_scored": len(vals),
            }
        else:
            summary["dimensions"][dim] = {"mean": None, "min": None, "max": None, "n_scored": 0}

    return summary


def to_markdown(results: List[EvaluationResult], title: str = "Evaluation Report") -> str:
    summary = summarize(results)
    lines = [f"# {title}", ""]
    lines.append(f"Evaluated **{summary['count']}** response(s).")
    if summary["overall"]:
        lines.append(f"Overall mean score: **{summary['overall']['mean']}** "
                      f"(min {summary['overall']['min']}, max {summary['overall']['max']})")
    lines.append("")

    lines.append("## Dimension Summary")
    lines.append("")
    lines.append("| Dimension | Mean | Min | Max | Scored |")
    lines.append("|---|---|---|---|---|")
    for dim in DIMENSIONS:
        d = summary["dimensions"][dim]
        lines.append(
            f"| {dim.replace('_', ' ').title()} | {d['mean']} | {d['min']} | "
            f"{d['max']} | {d['n_scored']}/{summary['count']} |"
        )
    lines.append("")

    lines.append("## Per-Item Results")
    lines.append("")
    for r in results:
        label = r.id or "(unnamed)"
        lines.append(f"### {label}")
        lines.append(f"- Overall score: **{r.overall_score}**")
        for dim in DIMENSIONS:
            score = r.dimension_scores.get(dim)
            notes = r.details.get(dim, {}).get("notes", [])
            note_str = f" — {'; '.join(notes)}" if notes else ""
            lines.append(f"  - {dim.replace('_', ' ').title()}: {score}{note_str}")
        lines.append("")

    return "\n".join(lines)


def save_report(results: List[EvaluationResult], json_path: str = None,
                 markdown_path: str = None) -> None:
    if json_path:
        with open(json_path, "w", encoding="utf-8") as f:
            f.write(to_json(results))
    if markdown_path:
        with open(markdown_path, "w", encoding="utf-8") as f:
            f.write(to_markdown(results))
