"""Matching rules, including the ones that decide how flattering the score is."""

from __future__ import annotations

import pytest

from toolcall.data.schemas import GoldCall, Tool, ToolCall
from toolcall.eval.ast_match import MatchConfig, call_matches, example_matches

WEATHER = Tool(
    name="get_weather",
    description="Weather lookup",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
)

LENIENT = MatchConfig(strict_types=False)


class TestSingleCall:
    def test_exact_match(self):
        pred = ToolCall("get_weather", {"city": "NYC"})
        gold = GoldCall("get_weather", {"city": ["NYC"]})
        assert call_matches(pred, gold, WEATHER)

    def test_wrong_function_name(self):
        assert not call_matches(ToolCall("get_time", {}), GoldCall("get_weather", {}), WEATHER)

    def test_alternate_accepted_value(self):
        gold = GoldCall("get_weather", {"city": ["NYC", "New York"]})
        assert call_matches(ToolCall("get_weather", {"city": "New York"}), gold, WEATHER)

    def test_case_insensitive_by_default(self):
        gold = GoldCall("get_weather", {"city": ["NYC"]})
        assert call_matches(ToolCall("get_weather", {"city": "nyc"}), gold, WEATHER)

    def test_case_sensitive_when_configured(self):
        gold = GoldCall("get_weather", {"city": ["NYC"]})
        assert not call_matches(
            ToolCall("get_weather", {"city": "nyc"}), gold, WEATHER, MatchConfig(case_sensitive=True)
        )

    def test_hallucinated_argument_fails(self):
        """Extra parameters break real APIs, so they are never acceptable."""
        pred = ToolCall("get_weather", {"city": "NYC", "units": "metric"})
        gold = GoldCall("get_weather", {"city": ["NYC"]})
        assert not call_matches(pred, gold, WEATHER)

    def test_missing_required_argument_fails(self):
        gold = GoldCall("get_weather", {"city": ["NYC"]})
        assert not call_matches(ToolCall("get_weather", {}), gold, WEATHER)

    def test_optional_argument_may_be_omitted(self):
        """An empty-string option marks a parameter the gold allows to be absent."""
        gold = GoldCall("get_weather", {"city": ["NYC"], "days": [3, ""]})
        assert call_matches(ToolCall("get_weather", {"city": "NYC"}), gold, WEATHER)

    def test_optional_argument_with_wrong_value_still_fails(self):
        gold = GoldCall("get_weather", {"city": ["NYC"], "days": [3, ""]})
        assert not call_matches(ToolCall("get_weather", {"city": "NYC", "days": 9}), gold, WEATHER)


class TestTypeHandling:
    def test_numeric_string_fails_strict(self):
        gold = GoldCall("get_weather", {"city": ["NYC"], "days": [3]})
        assert not call_matches(ToolCall("get_weather", {"city": "NYC", "days": "3"}), gold, WEATHER)

    def test_numeric_string_passes_lenient(self):
        gold = GoldCall("get_weather", {"city": ["NYC"], "days": [3]})
        assert call_matches(ToolCall("get_weather", {"city": "NYC", "days": "3"}), gold, WEATHER, LENIENT)

    def test_int_and_float_are_interchangeable(self):
        gold = GoldCall("f", {"x": [3]})
        assert call_matches(ToolCall("f", {"x": 3.0}), gold)

    def test_bool_does_not_satisfy_int(self):
        """Python's ``True == 1`` would otherwise let a bool through."""
        assert not call_matches(ToolCall("f", {"x": True}), GoldCall("f", {"x": [1]}))

    def test_int_does_not_satisfy_bool(self):
        assert not call_matches(ToolCall("f", {"x": 1}), GoldCall("f", {"x": [True]}))

    def test_none_matches_only_none(self):
        assert call_matches(ToolCall("f", {"x": None}), GoldCall("f", {"x": [None]}))
        assert not call_matches(ToolCall("f", {"x": 0}), GoldCall("f", {"x": [None]}))


class TestContainers:
    def test_list_order_matters_by_default(self):
        gold = GoldCall("f", {"xs": [[1, 2, 3]]})
        assert call_matches(ToolCall("f", {"xs": [1, 2, 3]}), gold)
        assert not call_matches(ToolCall("f", {"xs": [3, 2, 1]}), gold)

    def test_list_order_ignored_when_configured(self):
        gold = GoldCall("f", {"xs": [[1, 2, 3]]})
        cfg = MatchConfig(order_sensitive_lists=False)
        assert call_matches(ToolCall("f", {"xs": [3, 1, 2]}), gold, config=cfg)

    def test_nested_dict_compared_recursively(self):
        gold = GoldCall("f", {"opts": [{"a": 1, "b": "X"}]})
        assert call_matches(ToolCall("f", {"opts": {"a": 1, "b": "x"}}), gold)
        assert not call_matches(ToolCall("f", {"opts": {"a": 2, "b": "X"}}), gold)


class TestParallelCalls:
    def test_order_insensitive(self):
        preds = [ToolCall("b", {"x": 2}), ToolCall("a", {"x": 1})]
        golds = [GoldCall("a", {"x": [1]}), GoldCall("b", {"x": [2]})]
        assert example_matches(preds, golds)

    def test_count_must_match(self):
        preds = [ToolCall("a", {"x": 1})]
        golds = [GoldCall("a", {"x": [1]}), GoldCall("b", {"x": [2]})]
        assert not example_matches(preds, golds)

    def test_duplicate_names_distinct_arguments(self):
        """Two calls to the same tool must each find their own gold answer."""
        preds = [ToolCall("a", {"x": 2}), ToolCall("a", {"x": 1})]
        golds = [GoldCall("a", {"x": [1]}), GoldCall("a", {"x": [2]})]
        assert example_matches(preds, golds)

    def test_duplicate_names_one_wrong(self):
        preds = [ToolCall("a", {"x": 1}), ToolCall("a", {"x": 1})]
        golds = [GoldCall("a", {"x": [1]}), GoldCall("a", {"x": [2]})]
        assert not example_matches(preds, golds)

    def test_empty_prediction_matches_empty_gold(self):
        assert example_matches([], [])

    def test_call_on_abstention_example_fails(self):
        assert not example_matches([ToolCall("a", {})], [])


class TestGoldCallHelpers:
    def test_canonical_takes_first_option_and_drops_omissions(self):
        gold = GoldCall("f", {"a": ["x", "y"], "b": ["", 3]})
        assert gold.canonical() == ToolCall("f", {"a": "x"})

    def test_from_call_roundtrip(self):
        call = ToolCall("f", {"a": 1})
        assert GoldCall.from_call(call).canonical() == call
