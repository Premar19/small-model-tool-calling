"""Glaive parsing, with fixtures taken verbatim from the real dump."""

from __future__ import annotations

from toolcall.data.glaive import categorise, iter_turns, load_record, parse_call, parse_tools
from toolcall.data.schemas import Category

SYSTEM_ONE_TOOL = """SYSTEM: You are a helpful assistant with access to the following functions. Use them if required -
{
    "name": "get_news_headlines",
    "description": "Get the latest news headlines",
    "parameters": {
        "type": "object",
        "properties": {"country": {"type": "string", "description": "The country"}},
        "required": ["country"]
    }
}
"""

SYSTEM_TWO_TOOLS = (
    SYSTEM_ONE_TOOL
    + """{
    "name": "get_exchange_rate",
    "description": "Get the exchange rate",
    "parameters": {"type": "object", "properties": {"base": {"type": "string"}}, "required": ["base"]}
}
"""
)

CHAT_WITH_CALL = """USER: Can you tell me the latest news headlines for the United States?


ASSISTANT: <functioncall> {"name": "get_news_headlines", "arguments": '{"country": "United States"}'} <|endoftext|>


FUNCTION RESPONSE: {"headlines": ["a", "b"]}


ASSISTANT: Here are the headlines. <|endoftext|>
"""

CHAT_ABSTAIN = """USER: Can you book a flight for me from New York to London?


ASSISTANT: I'm sorry, but I don't have the capability to book flights. <|endoftext|>
"""


class TestParseTools:
    def test_single_tool(self):
        tools = parse_tools(SYSTEM_ONE_TOOL)
        assert [t.name for t in tools] == ["get_news_headlines"]
        assert tools[0].required == ["country"]

    def test_two_tools(self):
        assert [t.name for t in parse_tools(SYSTEM_TWO_TOOLS)] == ["get_news_headlines", "get_exchange_rate"]

    def test_no_tools(self):
        assert parse_tools("SYSTEM: You are a helpful assistant.") == []


class TestParseCall:
    """The payload looks like JSON but is not — `arguments` is single-quoted."""

    def test_quoted_arguments_form(self):
        call = parse_call("""{"name": "get_news_headlines", "arguments": '{"country": "United States"}'}""")
        assert call == __import__("toolcall.data.schemas", fromlist=["ToolCall"]).ToolCall(
            "get_news_headlines", {"country": "United States"}
        )

    def test_plain_json_form(self):
        call = parse_call('{"name": "f", "arguments": {"a": 1}}')
        assert call.name == "f"
        assert call.arguments == {"a": 1}

    def test_double_encoded_json_string(self):
        call = parse_call('{"name": "f", "arguments": "{\\"a\\": 1}"}')
        assert call.arguments == {"a": 1}

    def test_empty_arguments(self):
        call = parse_call("""{"name": "f", "arguments": '{}'}""")
        assert call.arguments == {}

    def test_nested_arguments(self):
        call = parse_call("""{"name": "f", "arguments": '{"a": {"b": [1, 2]}}'}""")
        assert call.arguments == {"a": {"b": [1, 2]}}

    def test_garbage_returns_none(self):
        assert parse_call("not a call at all") is None

    def test_empty_returns_none(self):
        assert parse_call("   ") is None


class TestTurns:
    def test_roles_and_order(self):
        turns = list(iter_turns(CHAT_WITH_CALL))
        assert [r for r, _ in turns] == ["USER", "ASSISTANT", "FUNCTION RESPONSE", "ASSISTANT"]

    def test_end_token_stripped(self):
        assert all("<|endoftext|>" not in c for _, c in iter_turns(CHAT_WITH_CALL))


class TestCategorise:
    def test_abstention(self):
        assert categorise(0, 3) is Category.IRRELEVANCE

    def test_simple_when_one_tool(self):
        assert categorise(1, 1) is Category.SIMPLE

    def test_multiple_when_several_tools(self):
        assert categorise(1, 3) is Category.MULTIPLE

    def test_parallel_when_several_calls(self):
        assert categorise(2, 1) is Category.PARALLEL


class TestLoadRecord:
    def test_call_example(self):
        ex = load_record({"system": SYSTEM_ONE_TOOL, "chat": CHAT_WITH_CALL}, 0)
        assert ex.id == "glaive-0"
        assert ex.category is Category.SIMPLE
        assert ex.expected[0].name == "get_news_headlines"
        assert ex.expected[0].canonical().arguments == {"country": "United States"}

    def test_only_the_first_exchange_is_used(self):
        """Later turns are conditioned on FUNCTION RESPONSE — a different task."""
        ex = load_record({"system": SYSTEM_ONE_TOOL, "chat": CHAT_WITH_CALL}, 0)
        assert len(ex.messages) == 1
        assert ex.messages[0]["role"] == "user"

    def test_abstention_example(self):
        ex = load_record({"system": SYSTEM_ONE_TOOL, "chat": CHAT_ABSTAIN}, 1)
        assert ex.is_abstention
        assert ex.category is Category.IRRELEVANCE

    def test_record_without_tools_is_dropped(self):
        assert load_record({"system": "SYSTEM: hello", "chat": CHAT_ABSTAIN}, 2) is None

    def test_record_without_user_turn_is_dropped(self):
        assert load_record({"system": SYSTEM_ONE_TOOL, "chat": "ASSISTANT: hi <|endoftext|>"}, 3) is None

    def test_unparseable_call_is_dropped_not_treated_as_abstention(self):
        """Scoring a broken call as 'chose not to call' would teach the wrong thing."""
        chat = "USER: hi\n\n\nASSISTANT: <functioncall> {broken <|endoftext|>\n"
        assert load_record({"system": SYSTEM_ONE_TOOL, "chat": chat}, 4) is None
