"""Running a generator over a dataset and scoring the results.

The one design decision worth flagging: a request that *failed* — an API error,
a CUDA OOM — is recorded with an `error` and excluded from the accuracy
denominator rather than counted as a wrong answer. Infrastructure failures that
masquerade as model failures are the fastest way to publish a number that is
quietly wrong, so they are counted and reported separately instead.
"""

from __future__ import annotations

from typing import Callable, Iterable, Sequence

from toolcall.data.schemas import ToolCall, ToolCallExample
from toolcall.eval.ast_match import MatchConfig, example_matches
from toolcall.eval.metrics import EvalRecord, aggregate
from toolcall.eval.parser import ParseStatus, parse_tool_calls
from toolcall.models.base import Generation, Generator

STRICT = MatchConfig(strict_types=True)
LENIENT = MatchConfig(strict_types=False)


def score_generation(example: ToolCallExample, generation: Generation) -> EvalRecord:
    """Turn one model response into a scored record."""
    if generation.failed:
        return EvalRecord(
            id=example.id,
            category=example.category,
            status=ParseStatus.EMPTY,
            correct_strict=False,
            correct_lenient=False,
            name_correct=False,
            expected=[c.to_dict() for c in example.expected],
            raw_output=generation.text,
            latency_s=generation.latency_s,
            error=generation.error,
        )

    if generation.calls is None:
        parsed = parse_tool_calls(generation.text)
        calls, status = parsed.calls, parsed.status
    else:
        # Native tool use — already structured, so no parse step can lose it.
        calls = list(generation.calls)
        status = ParseStatus.OK if calls else ParseStatus.EMPTY

    return EvalRecord(
        id=example.id,
        category=example.category,
        status=status,
        correct_strict=example_matches(calls, example.expected, example.tools, STRICT),
        correct_lenient=example_matches(calls, example.expected, example.tools, LENIENT),
        name_correct=_names_match(calls, example),
        predicted=[c.to_dict() for c in calls],
        expected=[c.to_dict() for c in example.expected],
        raw_output=generation.text,
        latency_s=generation.latency_s,
        output_tokens=generation.output_tokens,
        input_tokens=generation.meta.get("input_tokens"),
    )


def _names_match(calls: Sequence[ToolCall], example: ToolCallExample) -> bool:
    """Did the model pick the right tool(s), arguments aside?

    The gap between this and strict accuracy separates tool *selection* from
    argument *construction* — two different problems with two different fixes.
    """
    return sorted(c.name for c in calls) == sorted(g.name for g in example.expected)


def evaluate(
    generator: Generator,
    examples: Iterable[ToolCallExample],
    on_record: Callable[[EvalRecord], None] | None = None,
) -> list[EvalRecord]:
    """Run `generator` over `examples`, returning one record each."""
    records: list[EvalRecord] = []
    for example in examples:
        record = score_generation(example, generator.generate(example))
        records.append(record)
        if on_record is not None:
            on_record(record)
    return records


def evaluate_and_summarise(
    generator: Generator,
    examples: Iterable[ToolCallExample],
    on_record: Callable[[EvalRecord], None] | None = None,
) -> tuple[list[EvalRecord], dict]:
    records = evaluate(generator, examples, on_record=on_record)
    return records, aggregate(records)
