"""The parser decides what counts as a call at all, so it gets the most tests.

Cases here are the output shapes small models actually produce — including the
messy ones, which is the point.
"""

from __future__ import annotations

import pytest

from toolcall.eval.parser import ParseStatus, parse_tool_calls


def names(text: str) -> list[str]:
    return [c.name for c in parse_tool_calls(text).calls]


class TestQwenTags:
    def test_single_tagged_call(self):
        out = parse_tool_calls('<tool_call>\n{"name": "get_weather", "arguments": {"city": "NYC"}}\n</tool_call>')
        assert out.status is ParseStatus.OK
        assert out.calls[0].name == "get_weather"
        assert out.calls[0].arguments == {"city": "NYC"}

    def test_multiple_tagged_calls(self):
        text = (
            '<tool_call>{"name": "a", "arguments": {}}</tool_call>\n'
            '<tool_call>{"name": "b", "arguments": {"x": 1}}</tool_call>'
        )
        assert names(text) == ["a", "b"]

    def test_prose_around_tags_is_ignored(self):
        text = 'Sure, let me check.\n<tool_call>{"name": "a", "arguments": {}}</tool_call>\nDone!'
        assert names(text) == ["a"]


class TestJson:
    def test_fenced_json_array(self):
        text = '```json\n[{"name": "search", "arguments": {"q": "cats"}}]\n```'
        assert names(text) == ["search"]

    def test_bare_object(self):
        assert names('{"name": "ping", "arguments": {}}') == ["ping"]

    def test_json_buried_in_prose(self):
        text = 'I will call it now: {"name": "ping", "arguments": {"n": 3}} — that should do it.'
        out = parse_tool_calls(text)
        assert out.calls[0].arguments == {"n": 3}

    def test_openai_function_wrapper(self):
        text = '{"type": "function", "function": {"name": "f", "arguments": {"a": 1}}}'
        assert names(text) == ["f"]

    def test_tool_calls_envelope(self):
        text = '{"tool_calls": [{"name": "f", "arguments": {"a": 1}}, {"name": "g", "arguments": {}}]}'
        assert names(text) == ["f", "g"]

    def test_double_encoded_arguments(self):
        """Some templates emit the argument dict as a JSON *string*."""
        text = '{"name": "f", "arguments": "{\\"a\\": 1}"}'
        out = parse_tool_calls(text)
        assert out.calls[0].arguments == {"a": 1}

    def test_parameters_key_accepted(self):
        out = parse_tool_calls('{"name": "f", "parameters": {"a": 1}}')
        assert out.calls[0].arguments == {"a": 1}

    def test_braces_inside_strings_do_not_break_scanning(self):
        text = '{"name": "f", "arguments": {"q": "a } b { c"}}'
        out = parse_tool_calls(text)
        assert out.calls[0].arguments == {"q": "a } b { c"}


class TestPythonStyle:
    def test_bracketed_call_list(self):
        text = '[get_weather(city="NYC"), get_time(tz="EST")]'
        assert names(text) == ["get_weather", "get_time"]

    def test_single_call(self):
        out = parse_tool_calls('get_weather(city="NYC", days=3)')
        assert out.calls[0].arguments == {"city": "NYC", "days": 3}

    def test_dotted_tool_name(self):
        assert names('api.v1.get_user(id=7)') == ["api.v1.get_user"]

    def test_nested_literal_arguments(self):
        out = parse_tool_calls('f(opts={"a": [1, 2]}, flag=True)')
        assert out.calls[0].arguments == {"opts": {"a": [1, 2]}, "flag": True}

    def test_comma_inside_quoted_argument(self):
        out = parse_tool_calls('search(q="cats, dogs and birds")')
        assert out.calls[0].arguments == {"q": "cats, dogs and birds"}

    def test_positional_arguments_rejected(self):
        """A positional arg cannot be mapped to a parameter name, so it is not a call."""
        assert parse_tool_calls('get_weather("NYC")').status is ParseStatus.MALFORMED

    def test_non_literal_argument_rejected(self):
        assert parse_tool_calls("f(x=some_variable)").status is ParseStatus.MALFORMED


class TestAbstentionVsMalformed:
    """Abstaining is correct on the irrelevance split; mangling a call is not.

    Conflating the two would make an eager-but-broken model look well behaved.
    """

    @pytest.mark.parametrize(
        "text",
        [
            "I'm sorry, none of the available tools can answer that.",
            "No tool applies here.",
            "",
            "   ",
        ],
    )
    def test_plain_refusal_is_empty(self, text):
        assert parse_tool_calls(text).status is ParseStatus.EMPTY

    @pytest.mark.parametrize(
        "text",
        [
            '<tool_call>{"name": "f", "arguments": {</tool_call>',  # truncated
            '```json\n{"name": "f", "arguments": {"a": }\n```',  # invalid JSON
            '{"arguments": {"a": 1}}',  # no name
            '{"name": "", "arguments": {}}',  # empty name
        ],
    )
    def test_broken_call_is_malformed(self, text):
        assert parse_tool_calls(text).status is ParseStatus.MALFORMED

    def test_none_input(self):
        assert parse_tool_calls(None).status is ParseStatus.EMPTY

    def test_refusal_mentioning_a_tool_name_is_not_a_call(self):
        text = "I cannot use get_weather for that because no location was given."
        assert parse_tool_calls(text).status is ParseStatus.EMPTY
