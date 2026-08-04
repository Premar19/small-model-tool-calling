"""xLAM parsing, with fixtures taken verbatim from the real dump."""

from __future__ import annotations

import json

from toolcall.data.schemas import Category
from toolcall.data.xlam import (
    categorise,
    is_optional,
    load_record,
    load_tool,
    parse_type,
)

TOOL = {
    "name": "get_animes",
    "description": "Retrieves a list of animes.",
    "parameters": {
        "year_greater": {"description": "Released after year.", "type": "int, optional", "default": ""},
        "title": {"description": "Anime title.", "type": "str", "default": ""},
        "scores": {"description": "Score list.", "type": "List[int]", "default": ""},
    },
}

RECORD = {
    "id": 0,
    "query": "Where can I find live giveaways for beta access and games?",
    "tools": json.dumps([{"name": "live_giveaways_by_type", "description": "d", "parameters": {"type": {"description": "t", "type": "str", "default": "game"}}}]),
    "answers": json.dumps(
        [
            {"name": "live_giveaways_by_type", "arguments": {"type": "beta"}},
            {"name": "live_giveaways_by_type", "arguments": {"type": "game"}},
        ]
    ),
}


class TestParseType:
    def test_scalars(self):
        assert parse_type("str") == {"type": "string"}
        assert parse_type("int") == {"type": "integer"}
        assert parse_type("float") == {"type": "number"}
        assert parse_type("bool") == {"type": "boolean"}
        assert parse_type("dict") == {"type": "object"}

    def test_optional_suffix_does_not_change_the_base_type(self):
        assert parse_type("str, optional") == {"type": "string"}
        assert parse_type("int, optional") == {"type": "integer"}

    def test_list_generic(self):
        assert parse_type("List[int]") == {"type": "array", "items": {"type": "integer"}}

    def test_nested_list_generic(self):
        assert parse_type("List[List[int]]") == {
            "type": "array",
            "items": {"type": "array", "items": {"type": "integer"}},
        }

    def test_bare_list(self):
        assert parse_type("List") == {"type": "array"}

    def test_dict_generic_uses_value_type(self):
        """JSON object keys are always strings, so only the value type is modelled."""
        assert parse_type("Dict[str, int]") == {"type": "object", "additionalProperties": {"type": "integer"}}

    def test_unknown_type_is_unconstrained_not_wrong(self):
        assert parse_type("SomeCustomThing") == {}

    def test_any_is_unconstrained(self):
        assert parse_type("any") == {}

    def test_empty(self):
        assert parse_type("") == {}


class TestOptionality:
    """`default` is not a reliable signal — required params carry defaults too."""

    def test_optional_detected_from_type_string(self):
        assert is_optional("str, optional")
        assert not is_optional("str")

    def test_required_list_excludes_optional_params(self):
        tool = load_tool(TOOL)
        assert set(tool.required) == {"title", "scores"}
        assert "year_greater" not in tool.required

    def test_required_param_with_a_default_is_still_required(self):
        tool = load_tool(
            {"name": "f", "parameters": {"a": {"type": "str", "default": "game", "description": "d"}}}
        )
        assert tool.required == ["a"]

    def test_descriptions_preserved(self):
        tool = load_tool(TOOL)
        assert tool.properties["title"]["description"] == "Anime title."

    def test_nested_type_survives_into_the_schema(self):
        tool = load_tool(TOOL)
        assert tool.properties["scores"]["items"] == {"type": "integer"}


class TestCategorise:
    def test_parallel(self):
        assert categorise(2, 1) is Category.PARALLEL

    def test_simple(self):
        assert categorise(1, 1) is Category.SIMPLE

    def test_multiple(self):
        assert categorise(1, 4) is Category.MULTIPLE

    def test_abstention(self):
        assert categorise(0, 2) is Category.IRRELEVANCE


class TestLoadRecord:
    def test_parallel_record(self):
        ex = load_record(RECORD)
        assert ex.id == "xlam-0"
        assert ex.category is Category.PARALLEL
        assert len(ex.expected) == 2
        assert [g.name for g in ex.expected] == ["live_giveaways_by_type"] * 2

    def test_json_string_fields_are_decoded(self):
        ex = load_record(RECORD)
        assert ex.tools[0].name == "live_giveaways_by_type"

    def test_arguments_preserved_distinctly_across_parallel_calls(self):
        ex = load_record(RECORD)
        values = sorted(g.canonical().arguments["type"] for g in ex.expected)
        assert values == ["beta", "game"]

    def test_missing_query_dropped(self):
        assert load_record({**RECORD, "query": "  "}) is None

    def test_missing_tools_dropped(self):
        assert load_record({**RECORD, "tools": "[]"}) is None

    def test_unparseable_answers_dropped(self):
        assert load_record({**RECORD, "answers": '["not a call"]'}) is None
