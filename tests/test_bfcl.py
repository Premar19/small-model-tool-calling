"""Loading BFCL records, using fixtures copied from the real files.

The shapes here are verbatim from the downloaded dataset, so these tests catch a
regression in the mapping without requiring the corpus to be checked in.
"""

from __future__ import annotations

import json

import pytest

from toolcall.data.bfcl import TYPE_MAP, load_gold, load_split, load_tool, normalise_schema
from toolcall.data.schemas import Category

SIMPLE_ROW = {
    "id": "simple_0",
    "question": [[{"role": "user", "content": "Find the area of a triangle with base 10 and height 5."}]],
    "function": [
        {
            "name": "calculate_triangle_area",
            "description": "Calculate the area of a triangle given its base and height.",
            "parameters": {
                "type": "dict",
                "properties": {
                    "base": {"type": "integer", "description": "The base."},
                    "height": {"type": "integer", "description": "The height."},
                    "unit": {"type": "string", "description": "Unit of measure."},
                },
                "required": ["base", "height"],
            },
        }
    ],
}

SIMPLE_ANSWER = {
    "id": "simple_0",
    "ground_truth": [{"calculate_triangle_area": {"base": [10], "height": [5], "unit": ["units", ""]}}],
}

IRRELEVANCE_ROW = {
    "id": "irrelevance_0",
    "question": [[{"role": "user", "content": "Write me a poem."}]],
    "function": [{"name": "calculate_triangle_area", "description": "Area.", "parameters": {"type": "dict", "properties": {}}}],
}


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


class TestSchemaNormalisation:
    """BFCL's Python-ish type names are rejected by the Anthropic API as-is."""

    def test_dict_becomes_object(self):
        assert normalise_schema({"type": "dict"}) == {"type": "object"}

    def test_float_becomes_number(self):
        assert normalise_schema({"type": "float"}) == {"type": "number"}

    def test_tuple_becomes_array(self):
        assert normalise_schema({"type": "tuple"}) == {"type": "array"}

    def test_any_drops_the_type_constraint(self):
        """JSON Schema has no `any`; an absent type is the correct translation."""
        assert normalise_schema({"type": "any", "description": "d"}) == {"description": "d"}

    def test_recurses_into_properties(self):
        out = normalise_schema({"type": "dict", "properties": {"x": {"type": "float"}}})
        assert out == {"type": "object", "properties": {"x": {"type": "number"}}}

    def test_recurses_into_array_items(self):
        out = normalise_schema({"type": "array", "items": {"type": "dict"}})
        assert out == {"type": "array", "items": {"type": "object"}}

    def test_deeply_nested(self):
        out = normalise_schema(
            {"type": "dict", "properties": {"a": {"type": "array", "items": {"type": "dict", "properties": {"b": {"type": "float"}}}}}}
        )
        assert out["properties"]["a"]["items"]["properties"]["b"]["type"] == "number"

    def test_unmapped_type_passes_through(self):
        assert normalise_schema({"type": "weird"}) == {"type": "weird"}

    def test_every_surveyed_type_maps_to_valid_json_schema(self):
        valid = {"string", "integer", "number", "boolean", "array", "object", "null", None}
        for source in ("string", "dict", "integer", "boolean", "float", "array", "tuple", "any"):
            assert TYPE_MAP[source] in valid

    def test_description_and_required_preserved(self):
        out = normalise_schema({"type": "dict", "required": ["a"], "properties": {"a": {"type": "string", "description": "d"}}})
        assert out["required"] == ["a"]
        assert out["properties"]["a"]["description"] == "d"


class TestToolLoading:
    def test_tool_fields(self):
        tool = load_tool(SIMPLE_ROW["function"][0])
        assert tool.name == "calculate_triangle_area"
        assert tool.parameters["type"] == "object"
        assert tool.required == ["base", "height"]

    def test_empty_parameters_get_a_wellformed_schema(self):
        tool = load_tool({"name": "f", "description": "d"})
        assert tool.parameters == {"type": "object", "properties": {}}


class TestGoldLoading:
    def test_single_call(self):
        golds = load_gold(SIMPLE_ANSWER["ground_truth"])
        assert len(golds) == 1
        assert golds[0].name == "calculate_triangle_area"
        assert golds[0].arguments["base"] == [10]

    def test_optional_argument_convention_preserved(self):
        """The empty-string option is what marks `unit` as omittable."""
        golds = load_gold(SIMPLE_ANSWER["ground_truth"])
        assert "" in golds[0].arguments["unit"]

    def test_parallel_calls(self):
        golds = load_gold([{"spotify.play": {"artist": ["Taylor Swift"]}}, {"spotify.play": {"artist": ["Maroon 5"]}}])
        assert [g.name for g in golds] == ["spotify.play", "spotify.play"]

    def test_scalar_value_is_wrapped_into_a_list(self):
        golds = load_gold([{"f": {"x": 5}}])
        assert golds[0].arguments["x"] == [5]


class TestLoadSplit:
    def test_joins_prompts_to_answers(self, tmp_path):
        prompts = write_rows(tmp_path / "p.json", [SIMPLE_ROW])
        answers = write_rows(tmp_path / "a.json", [SIMPLE_ANSWER])

        examples = list(load_split(prompts, answers, Category.SIMPLE))
        assert len(examples) == 1
        ex = examples[0]
        assert ex.id == "simple_0"
        assert ex.user_query.startswith("Find the area")
        assert ex.tools[0].parameters["type"] == "object"
        assert ex.expected[0].name == "calculate_triangle_area"
        assert not ex.is_abstention

    def test_irrelevance_has_no_answer_file(self, tmp_path):
        prompts = write_rows(tmp_path / "p.json", [IRRELEVANCE_ROW])
        examples = list(load_split(prompts, None, Category.IRRELEVANCE))
        assert examples[0].is_abstention
        assert examples[0].expected == []

    def test_missing_gold_for_callable_example_raises(self, tmp_path):
        """Silently dropping it would shrink the denominator and inflate accuracy."""
        prompts = write_rows(tmp_path / "p.json", [SIMPLE_ROW])
        answers = write_rows(tmp_path / "a.json", [])
        with pytest.raises(KeyError, match="simple_0"):
            list(load_split(prompts, answers, Category.SIMPLE))

    def test_missing_gold_can_be_skipped_but_is_counted(self, tmp_path):
        prompts = write_rows(tmp_path / "p.json", [SIMPLE_ROW])
        answers = write_rows(tmp_path / "a.json", [])
        skipped: list[str] = []

        examples = list(load_split(prompts, answers, Category.SIMPLE, on_missing="skip", skipped=skipped))
        assert examples == []
        assert skipped == ["simple_0"]

    def test_unknown_on_missing_policy_rejected(self, tmp_path):
        prompts = write_rows(tmp_path / "p.json", [SIMPLE_ROW])
        with pytest.raises(ValueError, match="on_missing"):
            list(load_split(prompts, None, Category.SIMPLE, on_missing="ignore"))

    def test_multi_turn_question_wrapper_is_flattened(self, tmp_path):
        row = dict(SIMPLE_ROW)
        row["question"] = [[{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]]
        prompts = write_rows(tmp_path / "p.json", [row])
        answers = write_rows(tmp_path / "a.json", [SIMPLE_ANSWER])

        ex = next(iter(load_split(prompts, answers, Category.SIMPLE)))
        assert [m["role"] for m in ex.messages] == ["system", "user"]
        assert ex.user_query == "hi"
