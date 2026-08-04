"""Tool-name sanitisation for the Anthropic API.

BFCL names contain dots; the API rejects anything outside
``^[a-zA-Z0-9_-]{1,128}$``. The substitution has to be reversible, because
predictions are scored against the dataset's original names.
"""

from __future__ import annotations

import re

from toolcall.data.schemas import Tool
from toolcall.models.api import sanitise_tool_names

API_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{1,128}$")


def tool(name: str) -> Tool:
    return Tool(name=name, description="d", parameters={"type": "object", "properties": {}})


class TestSanitise:
    def test_dotted_name_is_accepted_by_the_api_pattern(self):
        payloads, _ = sanitise_tool_names([tool("market_performance.get_data")])
        assert API_PATTERN.match(payloads[0]["name"])

    def test_mapping_reverses_to_the_original(self):
        payloads, reverse = sanitise_tool_names([tool("train_ticket.buy")])
        assert reverse[payloads[0]["name"]] == "train_ticket.buy"

    def test_plain_names_pass_through_unchanged(self):
        payloads, reverse = sanitise_tool_names([tool("get_weather")])
        assert payloads[0]["name"] == "get_weather"
        assert reverse["get_weather"] == "get_weather"

    def test_multiple_dots(self):
        payloads, reverse = sanitise_tool_names([tool("api.v1.get_user")])
        assert API_PATTERN.match(payloads[0]["name"])
        assert reverse[payloads[0]["name"]] == "api.v1.get_user"

    def test_collision_after_substitution_stays_one_to_one(self):
        """`a.b` and `a_b` both map toward `a_b`; the map must not lose one."""
        payloads, reverse = sanitise_tool_names([tool("a.b"), tool("a_b")])
        names = [p["name"] for p in payloads]
        assert len(set(names)) == 2
        assert set(reverse.values()) == {"a.b", "a_b"}

    def test_every_name_matches_the_api_pattern(self):
        awkward = ["a.b", "a b", "a/b", "a:b", "café.tool", "x" * 200, "1.2.3"]
        payloads, _ = sanitise_tool_names([tool(n) for n in awkward])
        for payload in payloads:
            assert API_PATTERN.match(payload["name"]), payload["name"]

    def test_long_name_is_truncated_within_limit(self):
        payloads, reverse = sanitise_tool_names([tool("z" * 300)])
        assert len(payloads[0]["name"]) <= 128
        assert reverse[payloads[0]["name"]] == "z" * 300

    def test_schema_is_carried_through(self):
        t = Tool(
            name="x.y",
            description="desc",
            parameters={"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
        )
        payloads, _ = sanitise_tool_names([t])
        assert payloads[0]["input_schema"]["required"] == ["a"]
        assert payloads[0]["description"] == "desc"

    def test_empty_parameters_get_a_wellformed_schema(self):
        payloads, _ = sanitise_tool_names([Tool(name="x.y", description="d", parameters={})])
        assert payloads[0]["input_schema"] == {"type": "object", "properties": {}}

    def test_empty_tool_list(self):
        payloads, reverse = sanitise_tool_names([])
        assert payloads == [] and reverse == {}
