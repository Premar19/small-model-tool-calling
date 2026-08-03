"""Normalised representation of a tool-calling example.

Every source dataset (xLAM, Glaive, BFCL) is mapped into `ToolCallExample` at
load time, so nothing downstream has to know where a row came from.

Gold answers follow BFCL's `possible_answer` convention: each argument maps to a
*list of acceptable values* rather than a single value, because there is often
more than one correct way to fill a parameter ("NYC" / "New York"). A genuine
list-valued argument is therefore a list of lists.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator


class Category(str, Enum):
    """What kind of behaviour the example is testing."""

    SIMPLE = "simple"  # one tool offered, one call expected
    MULTIPLE = "multiple"  # several tools offered, one call expected
    PARALLEL = "parallel"  # more than one call expected
    IRRELEVANCE = "irrelevance"  # no call expected — the model should abstain


@dataclass(frozen=True)
class Tool:
    """A tool offered to the model, in JSON-Schema form."""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def required(self) -> list[str]:
        return list(self.parameters.get("required", []))

    @property
    def properties(self) -> dict[str, Any]:
        return dict(self.parameters.get("properties", {}))

    def to_openai(self) -> dict[str, Any]:
        """Render in the OpenAI/Qwen `tools=[...]` format chat templates expect."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters or {"type": "object", "properties": {}},
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Tool:
        # Accepts both the bare form and the OpenAI {"type","function"} wrapper.
        fn = raw.get("function", raw)
        return cls(
            name=fn["name"],
            description=fn.get("description", ""),
            parameters=fn.get("parameters", {}) or {},
        )


@dataclass(frozen=True)
class ToolCall:
    """A concrete call — what a model actually produced."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}


@dataclass(frozen=True)
class GoldCall:
    """An expected call, where every argument holds its acceptable values.

    An argument that may legitimately be omitted should include `""` among its
    accepted values, matching BFCL's convention for optional parameters.
    """

    name: str
    arguments: dict[str, list[Any]] = field(default_factory=dict)

    def canonical(self) -> ToolCall:
        """The first acceptable value for each argument — used for training targets."""
        return ToolCall(
            name=self.name,
            arguments={k: v[0] for k, v in self.arguments.items() if v and v[0] != ""},
        )

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": self.arguments}

    @classmethod
    def from_call(cls, call: ToolCall) -> GoldCall:
        """Lift a concrete call into a gold answer with one acceptable value each."""
        return cls(name=call.name, arguments={k: [v] for k, v in call.arguments.items()})


@dataclass
class ToolCallExample:
    """One evaluation or training row."""

    id: str
    messages: list[dict[str, str]]  # chat history, ending with the user turn
    tools: list[Tool]
    expected: list[GoldCall]  # empty => the model should not call anything
    category: Category
    source: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def is_abstention(self) -> bool:
        return len(self.expected) == 0

    @property
    def user_query(self) -> str:
        """Last user turn — handy for logging and error analysis."""
        for msg in reversed(self.messages):
            if msg.get("role") == "user":
                return msg.get("content", "")
        return ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "messages": self.messages,
            "tools": [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in self.tools],
            "expected": [c.to_dict() for c in self.expected],
            "category": self.category.value,
            "source": self.source,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ToolCallExample:
        return cls(
            id=raw["id"],
            messages=raw["messages"],
            tools=[Tool.from_dict(t) for t in raw.get("tools", [])],
            expected=[GoldCall(name=c["name"], arguments=c.get("arguments", {})) for c in raw.get("expected", [])],
            category=Category(raw["category"]),
            source=raw.get("source", "unknown"),
            meta=raw.get("meta", {}),
        )


def write_jsonl(path: str | Path, examples: Iterable[ToolCallExample]) -> int:
    """Write examples as JSONL, creating parent directories. Returns the count."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> Iterator[ToolCallExample]:
    """Stream examples back from JSONL."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield ToolCallExample.from_dict(json.loads(line))
