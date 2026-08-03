"""End-to-end scoring: a fake generator in, a metrics table out."""

from __future__ import annotations

from toolcall.data.schemas import Category, GoldCall, Tool, ToolCall, ToolCallExample
from toolcall.eval.harness import evaluate_and_summarise, score_generation
from toolcall.eval.metrics import aggregate
from toolcall.eval.parser import ParseStatus
from toolcall.models.base import Generation

WEATHER = Tool(
    name="get_weather",
    description="Weather lookup",
    parameters={"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
)


def example(id_: str, category: Category, expected: list[GoldCall]) -> ToolCallExample:
    return ToolCallExample(
        id=id_,
        messages=[{"role": "user", "content": "weather in NYC?"}],
        tools=[WEATHER],
        expected=expected,
        category=category,
        source="test",
    )


CALLABLE = example("a", Category.SIMPLE, [GoldCall("get_weather", {"city": ["NYC"]})])
ABSTAIN = example("b", Category.IRRELEVANCE, [])


class FakeGenerator:
    """Replays a scripted response per example id."""

    name = "fake"

    def __init__(self, responses: dict[str, Generation]):
        self.responses = responses

    def generate(self, ex: ToolCallExample) -> Generation:
        return self.responses[ex.id]


class TestScoring:
    def test_native_tool_use_bypasses_the_parser(self):
        gen = Generation(text="", calls=[ToolCall("get_weather", {"city": "NYC"})])
        record = score_generation(CALLABLE, gen)
        assert record.status is ParseStatus.OK
        assert record.correct_strict

    def test_free_text_is_parsed(self):
        gen = Generation(text='[{"name": "get_weather", "arguments": {"city": "NYC"}}]')
        record = score_generation(CALLABLE, gen)
        assert record.status is ParseStatus.OK
        assert record.correct_strict

    def test_native_empty_call_list_is_abstention_not_malformed(self):
        record = score_generation(ABSTAIN, Generation(text="No tool applies.", calls=[]))
        assert record.status is ParseStatus.EMPTY
        assert record.correct_strict

    def test_name_correct_but_arguments_wrong(self):
        gen = Generation(text="", calls=[ToolCall("get_weather", {"city": "Boston"})])
        record = score_generation(CALLABLE, gen)
        assert record.name_correct
        assert not record.correct_strict

    def test_strict_and_lenient_diverge_on_type(self):
        ex = example("c", Category.SIMPLE, [GoldCall("get_weather", {"city": ["NYC"]})])
        ex.expected = [GoldCall("get_weather", {"city": ["NYC"]})]
        gen = Generation(text="", calls=[ToolCall("get_weather", {"city": "NYC"})])
        record = score_generation(ex, gen)
        assert record.correct_strict and record.correct_lenient


class TestFailedRequests:
    """A failed request must not look like a wrong answer."""

    def test_error_record_is_flagged(self):
        record = score_generation(CALLABLE, Generation(error="RateLimitError: 429"))
        assert record.error is not None
        assert not record.correct_strict

    def test_errors_excluded_from_denominator(self):
        good = score_generation(CALLABLE, Generation(calls=[ToolCall("get_weather", {"city": "NYC"})]))
        failed = score_generation(CALLABLE, Generation(error="boom"))

        summary = aggregate([good, failed])
        assert summary["n"] == 1  # the failure is not counted as an attempt
        assert summary["n_errors"] == 1
        assert summary["ast_accuracy_strict"] == 1.0

    def test_all_errors_reports_no_attempts(self):
        summary = aggregate([score_generation(CALLABLE, Generation(error="boom"))])
        assert summary == {"n": 0, "n_errors": 1}


class TestEndToEnd:
    def test_mixed_run_summary(self):
        generator = FakeGenerator(
            {
                "a": Generation(calls=[ToolCall("get_weather", {"city": "NYC"})], latency_s=0.5),
                "b": Generation(text="No tool applies.", calls=[], latency_s=0.2),
            }
        )
        records, summary = evaluate_and_summarise(generator, [CALLABLE, ABSTAIN])

        assert len(records) == 2
        assert summary["ast_accuracy_strict"] == 1.0
        assert summary["abstention_accuracy"] == 1.0
        assert summary["false_call_rate"] == 0.0
        assert summary["by_category"]["simple"]["n"] == 1
        assert summary["by_category"]["irrelevance"]["n"] == 1

    def test_eager_model_penalised_on_irrelevance(self):
        """Calling a tool when abstention was correct is the failure that matters."""
        generator = FakeGenerator({"b": Generation(calls=[ToolCall("get_weather", {"city": "NYC"})])})
        _, summary = evaluate_and_summarise(generator, [ABSTAIN])

        assert summary["false_call_rate"] == 1.0
        assert summary["abstention_accuracy"] == 0.0
        assert summary["ast_accuracy_strict"] == 0.0
