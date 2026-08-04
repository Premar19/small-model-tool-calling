"""Per-example records and the aggregate metrics computed from them.

The headline number is strict AST accuracy, but a single accuracy figure hides
the failure modes that matter when a model is driving a real agent. Recorded
alongside it:

`malformed_rate`
    Output that clearly attempted a call but could not be parsed. This is the
    number that predicts agent-loop breakage, and it is what fine-tuning tends
    to fix first.

`false_call_rate`
    Calls made on the irrelevance split, where abstaining was correct. Small
    models are eager; offering a tool is often enough to make them use it.

`name_accuracy`
    Right function, arguments possibly wrong. The gap between this and strict
    accuracy separates tool *selection* from argument *construction* — usually
    two different problems needing two different fixes.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from toolcall.data.schemas import Category
from toolcall.eval.parser import ParseStatus


@dataclass
class EvalRecord:
    """The outcome of running one model on one example."""

    id: str
    category: Category
    status: ParseStatus
    correct_strict: bool
    correct_lenient: bool
    name_correct: bool
    predicted: list[dict[str, Any]] = field(default_factory=list)
    expected: list[dict[str, Any]] = field(default_factory=list)
    raw_output: str = ""
    latency_s: float | None = None
    output_tokens: int | None = None
    input_tokens: int | None = None  # needed to price an API run rather than estimate it
    # Set when the *request* failed (API error, CUDA OOM). Such records are
    # reported but kept out of the accuracy denominator — an infrastructure
    # failure scored as a wrong answer is a quietly wrong number.
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["category"] = self.category.value
        payload["status"] = self.status.value
        return payload


def _mean(values: Sequence[float]) -> float:
    return statistics.fmean(values) if values else 0.0


def aggregate(records: Sequence[EvalRecord]) -> dict[str, Any]:
    """Roll per-example records up into the metrics table.

    Failed requests are counted in `n_errors` and excluded from every rate, so a
    flaky network or an OOM cannot depress a model's apparent accuracy.
    """
    n_errors = sum(1 for r in records if r.error)
    records = [r for r in records if not r.error]

    if not records:
        return {"n": 0, "n_errors": n_errors}

    callable_records = [r for r in records if r.category is not Category.IRRELEVANCE]
    irrelevance = [r for r in records if r.category is Category.IRRELEVANCE]

    summary: dict[str, Any] = {
        "n": len(records),
        "n_errors": n_errors,
        "ast_accuracy_strict": _mean([r.correct_strict for r in records]),
        "ast_accuracy_lenient": _mean([r.correct_lenient for r in records]),
        "name_accuracy": _mean([r.name_correct for r in callable_records]),
        "malformed_rate": _mean([r.status is ParseStatus.MALFORMED for r in records]),
    }

    if irrelevance:
        # On this split, "made any call at all" is the error.
        summary["abstention_accuracy"] = _mean([r.status is not ParseStatus.OK for r in irrelevance])
        summary["false_call_rate"] = _mean([r.status is ParseStatus.OK for r in irrelevance])

    latencies = [r.latency_s for r in records if r.latency_s is not None]
    if latencies:
        ordered = sorted(latencies)
        summary["latency_s_mean"] = _mean(ordered)
        summary["latency_s_p50"] = ordered[len(ordered) // 2]
        summary["latency_s_p95"] = ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]

    out_tokens = [r.output_tokens for r in records if r.output_tokens is not None]
    if out_tokens:
        summary["output_tokens_mean"] = _mean(out_tokens)
        summary["output_tokens_total"] = sum(out_tokens)

    in_tokens = [r.input_tokens for r in records if r.input_tokens is not None]
    if in_tokens:
        summary["input_tokens_mean"] = _mean(in_tokens)
        summary["input_tokens_total"] = sum(in_tokens)

    summary["by_category"] = {
        category.value: {
            "n": len(rows),
            "ast_accuracy_strict": _mean([r.correct_strict for r in rows]),
            "malformed_rate": _mean([r.status is ParseStatus.MALFORMED for r in rows]),
        }
        for category in Category
        if (rows := [r for r in records if r.category is category])
    }

    return summary


def write_records(path: str | Path, records: Iterable[EvalRecord]) -> int:
    """Persist per-example records so error analysis does not need a re-run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def write_summary(path: str | Path, summary: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def format_summary(summary: dict[str, Any], title: str = "") -> str:
    """Render a summary as a readable block for the terminal or the report."""
    if not summary.get("n"):
        return f"{title}: no records"

    lines = [f"{title} (n={summary['n']})" if title else f"n={summary['n']}"]
    if summary.get("n_errors"):
        lines.append(f"  {'failed requests':<24} {summary['n_errors']} (excluded from all rates)")
    for key in (
        "ast_accuracy_strict",
        "ast_accuracy_lenient",
        "name_accuracy",
        "malformed_rate",
        "abstention_accuracy",
        "false_call_rate",
    ):
        if key in summary:
            lines.append(f"  {key:<24} {summary[key]:.1%}")

    for key in ("latency_s_p50", "latency_s_p95"):
        if key in summary:
            lines.append(f"  {key:<24} {summary[key]:.2f}s")

    if summary.get("by_category"):
        lines.append("  by category:")
        for name, stats in summary["by_category"].items():
            lines.append(
                f"    {name:<14} n={stats['n']:<5} strict={stats['ast_accuracy_strict']:.1%} "
                f"malformed={stats['malformed_rate']:.1%}"
            )

    return "\n".join(lines)
