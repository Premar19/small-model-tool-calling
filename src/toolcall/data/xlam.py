"""Loading Salesforce's xlam-function-calling-60k as training data.

xLAM is the complement to Glaive: 52.6% of its examples need more than one call
and it offers up to 6+ tools per query, where Glaive has no parallel examples at
all and never offers more than two tools. Glaive in turn supplies the abstention
examples xLAM lacks entirely. Neither alone covers the evaluation set.

The repair work here is the parameter schemas. xLAM describes parameters with
Python type annotations rather than JSON Schema:

    {"year_greater": {"type": "int, optional", "description": ..., "default": ""}}

Two things follow. Types need parsing rather than a lookup table, because
``List[List[int]]`` is a real value that has to become a nested array schema. And
optionality lives in the *type string*: the ``", optional"`` suffix is the only
reliable signal. ``default`` looks like it should work but does not — 19,478
required parameters in the corpus also carry one.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

from toolcall.data.schemas import Category, GoldCall, Tool, ToolCall, ToolCallExample

# Base Python type names → JSON Schema. None means "emit no type constraint".
SCALARS: dict[str, str | None] = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "dict": "object",
    "object": "object",
    "list": "array",
    "array": "array",
    "tuple": "array",
    "any": None,
    "none": "null",
}

GENERIC = re.compile(r"^(list|tuple|dict|set)\s*\[(.+)\]$", re.IGNORECASE)
OPTIONAL_SUFFIX = re.compile(r",\s*optional\s*$", re.IGNORECASE)


def is_optional(type_string: str) -> bool:
    """Optionality is encoded in the type string, not in `default`."""
    return bool(OPTIONAL_SUFFIX.search(type_string or ""))


def strip_optional(type_string: str) -> str:
    return OPTIONAL_SUFFIX.sub("", type_string or "").strip()


def parse_type(type_string: str) -> dict[str, Any]:
    """Turn a Python type annotation into a JSON Schema fragment.

    Handles nested generics, so ``List[List[int]]`` becomes an array of arrays of
    integers rather than a bare array.
    """
    text = strip_optional(type_string).strip()
    if not text:
        return {}

    generic = GENERIC.match(text)
    if generic:
        container, inner = generic.group(1).lower(), generic.group(2).strip()
        if container == "dict":
            # Dict[K, V] — JSON object keys are always strings, so only V matters.
            value = inner.split(",", 1)[-1].strip()
            schema: dict[str, Any] = {"type": "object"}
            item = parse_type(value)
            if item:
                schema["additionalProperties"] = item
            return schema
        schema = {"type": "array"}
        item = parse_type(inner)
        if item:
            schema["items"] = item
        return schema

    mapped = SCALARS.get(text.lower())
    if mapped is None:
        # Either an explicit `any`, or a type name we do not model. Both are best
        # represented as an unconstrained value rather than a wrong constraint.
        return {}
    return {"type": mapped}


def load_tool(raw: dict[str, Any]) -> Tool:
    """Convert one xLAM tool definition into a JSON Schema tool."""
    properties: dict[str, Any] = {}
    required: list[str] = []

    for name, spec in (raw.get("parameters") or {}).items():
        if not isinstance(spec, dict):
            continue
        type_string = str(spec.get("type", ""))
        schema = parse_type(type_string)
        if spec.get("description"):
            schema["description"] = spec["description"]
        properties[name] = schema
        if not is_optional(type_string):
            required.append(name)

    parameters: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required

    return Tool(name=raw["name"], description=raw.get("description", ""), parameters=parameters)


def _loads(value: Any) -> Any:
    """xLAM stores `tools` and `answers` as JSON *strings*."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return []
    return value or []


def categorise(n_calls: int, n_tools: int) -> Category:
    if n_calls == 0:
        return Category.IRRELEVANCE
    if n_calls > 1:
        return Category.PARALLEL
    return Category.SIMPLE if n_tools <= 1 else Category.MULTIPLE


def load_record(record: dict[str, Any]) -> ToolCallExample | None:
    """Convert one xLAM record, or None if it is unusable."""
    query = (record.get("query") or "").strip()
    raw_tools = _loads(record.get("tools"))
    raw_answers = _loads(record.get("answers"))

    if not query or not isinstance(raw_tools, list) or not raw_tools:
        return None

    tools = [load_tool(t) for t in raw_tools if isinstance(t, dict) and t.get("name")]
    if not tools:
        return None

    calls: list[ToolCall] = []
    for answer in raw_answers if isinstance(raw_answers, list) else []:
        if isinstance(answer, dict) and isinstance(answer.get("name"), str):
            arguments = answer.get("arguments")
            calls.append(ToolCall(name=answer["name"], arguments=arguments if isinstance(arguments, dict) else {}))

    if raw_answers and not calls:
        return None  # answers present but unparseable — training on it teaches noise

    return ToolCallExample(
        id=f"xlam-{record.get('id')}",
        messages=[{"role": "user", "content": query}],
        tools=tools,
        expected=[GoldCall.from_call(c) for c in calls],
        category=categorise(len(calls), len(tools)),
        source="xlam",
        meta={"n_tools": len(tools)},
    )


def load_examples(path: str | Path, limit: int | None = None) -> Iterator[ToolCallExample]:
    """Stream usable training examples from the xLAM dump."""
    with Path(path).open(encoding="utf-8") as fh:
        records = json.load(fh)

    produced = 0
    for record in records:
        example = load_record(record)
        if example is None:
            continue
        yield example
        produced += 1
        if limit is not None and produced >= limit:
            return
