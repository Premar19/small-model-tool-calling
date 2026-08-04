"""Hard-negative synthesis.

The property that matters: the tool satisfying the request is gone, plausible
distractors remain, and the example is indistinguishable from a real abstention
case by anything other than its content.
"""

from __future__ import annotations

import random

from toolcall.data.hard_negatives import donor_tools, generate, make_hard_negative
from toolcall.data.schemas import Category, GoldCall, Tool, ToolCallExample


def tool(name: str) -> Tool:
    return Tool(name=name, description=f"{name} does a thing", parameters={"type": "object", "properties": {}})


def example(id_: str, tools: list[str], calls: list[str], category=Category.MULTIPLE) -> ToolCallExample:
    return ToolCallExample(
        id=id_,
        messages=[{"role": "user", "content": "do the thing"}],
        tools=[tool(t) for t in tools],
        expected=[GoldCall(name=c, arguments={}) for c in calls],
        category=category,
        source="test",
    )


DONORS = [tool(f"donor_{i}") for i in range(10)]


class TestMakeHardNegative:
    def test_gold_tool_is_removed(self):
        ex = example("a", ["get_weather", "convert_currency", "send_email"], ["get_weather"])
        neg = make_hard_negative(ex, DONORS, random.Random(0))
        assert "get_weather" not in {t.name for t in neg.tools}

    def test_distractors_are_kept(self):
        ex = example("a", ["get_weather", "convert_currency", "send_email"], ["get_weather"])
        neg = make_hard_negative(ex, DONORS, random.Random(0))
        assert {"convert_currency", "send_email"} <= {t.name for t in neg.tools}

    def test_becomes_an_abstention(self):
        neg = make_hard_negative(example("a", ["x", "y"], ["x"]), DONORS, random.Random(0))
        assert neg.expected == []
        assert neg.is_abstention
        assert neg.category is Category.IRRELEVANCE

    def test_query_is_unchanged(self):
        ex = example("a", ["x", "y"], ["x"])
        neg = make_hard_negative(ex, DONORS, random.Random(0))
        assert neg.user_query == ex.user_query

    def test_provenance_recorded(self):
        neg = make_hard_negative(example("a", ["x", "y"], ["x"]), DONORS, random.Random(0))
        assert neg.meta["derived_from"] == "a"
        assert neg.meta["removed_tools"] == ["x"]

    def test_tool_count_topped_up_from_donors(self):
        """Otherwise 'few tools' becomes a shortcut for 'decline'."""
        ex = example("a", ["only_tool"], ["only_tool"], category=Category.SIMPLE)
        neg = make_hard_negative(ex, DONORS, random.Random(0))
        assert len(neg.tools) >= 2
        assert "only_tool" not in {t.name for t in neg.tools}

    def test_donor_never_reintroduces_the_removed_tool(self):
        """A donor pool containing the removed tool must not smuggle it back in."""
        ex = example("a", ["get_weather"], ["get_weather"], category=Category.SIMPLE)
        donors = [tool("get_weather"), tool("safe_a"), tool("safe_b")]
        neg = make_hard_negative(ex, donors, random.Random(0))
        assert "get_weather" not in {t.name for t in neg.tools}
        assert len(neg.tools) >= 2

    def test_returns_none_when_donors_cannot_reach_min_tools(self):
        """Better to emit nothing than an example with a giveaway tool count."""
        ex = example("a", ["get_weather"], ["get_weather"], category=Category.SIMPLE)
        donors = [tool("get_weather"), tool("only_safe_donor")]
        assert make_hard_negative(ex, donors, random.Random(0)) is None

    def test_no_duplicate_tools(self):
        ex = example("a", ["x"], ["x"], category=Category.SIMPLE)
        neg = make_hard_negative(ex, DONORS, random.Random(1))
        names = [t.name for t in neg.tools]
        assert len(names) == len(set(names))

    def test_parallel_example_removes_every_gold_tool(self):
        ex = example("a", ["x", "y", "z"], ["x", "y"], category=Category.PARALLEL)
        neg = make_hard_negative(ex, DONORS, random.Random(0))
        assert {"x", "y"} & {t.name for t in neg.tools} == set()

    def test_abstention_input_returns_none(self):
        ex = example("a", ["x", "y"], [], category=Category.IRRELEVANCE)
        assert make_hard_negative(ex, DONORS, random.Random(0)) is None

    def test_gold_naming_an_unoffered_tool_returns_none(self):
        """An inconsistent source example must not become a silent negative."""
        ex = example("a", ["x", "y"], ["not_offered"])
        assert make_hard_negative(ex, DONORS, random.Random(0)) is None

    def test_no_donors_and_too_few_tools_returns_none(self):
        ex = example("a", ["only"], ["only"], category=Category.SIMPLE)
        assert make_hard_negative(ex, [], random.Random(0)) is None


class TestGenerate:
    def test_respects_count(self):
        pool = [example(f"e{i}", ["x", "y"], ["x"]) for i in range(20)]
        assert len(generate(pool, 5, DONORS)) == 5

    def test_caps_at_available_sources(self):
        pool = [example(f"e{i}", ["x", "y"], ["x"]) for i in range(3)]
        assert len(generate(pool, 10, DONORS)) == 3

    def test_all_outputs_are_abstentions(self):
        pool = [example(f"e{i}", ["x", "y", "z"], ["x"]) for i in range(10)]
        assert all(n.is_abstention for n in generate(pool, 10, DONORS))

    def test_deterministic_for_a_seed(self):
        pool = [example(f"e{i}", ["x", "y"], ["x"]) for i in range(20)]
        a = [n.id for n in generate(pool, 5, DONORS, seed=7)]
        b = [n.id for n in generate(pool, 5, DONORS, seed=7)]
        assert a == b


class TestDonorTools:
    def test_collects_unique_tools(self):
        pool = [example("a", ["x", "y"], ["x"]), example("b", ["y", "z"], ["y"])]
        assert sorted(t.name for t in donor_tools(pool)) == ["x", "y", "z"]

    def test_respects_limit(self):
        pool = [example(f"e{i}", [f"t{i}", f"u{i}"], [f"t{i}"]) for i in range(20)]
        assert len(donor_tools(pool, limit=5)) == 5
