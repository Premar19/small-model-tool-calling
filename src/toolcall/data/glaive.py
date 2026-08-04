"""Loading glaive-function-calling-v2 as *training* data.

Glaive is the textbook, BFCL is the exam — nothing here is ever evaluated on.

The format needs more repair than BFCL's. Records are two strings: a `system`
string with tool schemas embedded as text after a prose header, and a `chat`
string holding the whole multi-turn conversation with ``USER:`` / ``ASSISTANT:``
/ ``FUNCTION RESPONSE:`` markers.

The trap is the call payload itself. It looks like JSON but is not:

    {"name": "get_news_headlines", "arguments": '{"country": "United States"}'}

`arguments` is a *single-quoted* string, which no JSON parser accepts. 96.6% of
calls take this form and the remaining 3.4% are genuine JSON, so both paths are
handled. Parsing only the valid-JSON minority would silently throw away almost
the entire training set.

Only the first user turn and the assistant's reply to it are used. Later turns
are conditioned on ``FUNCTION RESPONSE`` content, which is a different task
(interpreting a result) from the one being trained here (deciding on a call).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

from toolcall.data.schemas import Category, GoldCall, Tool, ToolCall, ToolCallExample
from toolcall.eval.parser import iter_balanced_spans

CALL_BLOCK = re.compile(r"<functioncall>\s*(.*?)\s*(?:<\|endoftext\|>|$)", re.DOTALL)
TURN_SPLIT = re.compile(r"^(USER|ASSISTANT|FUNCTION RESPONSE):\s*", re.MULTILINE)
NAME_AND_ARGS = re.compile(r'"name"\s*:\s*"([^"]+)"\s*,\s*"arguments"\s*:\s*(.+?)\s*\}\s*$', re.DOTALL)
END_TOKEN = "<|endoftext|>"


def parse_tools(system: str) -> list[Tool]:
    """Pull tool schemas out of Glaive's prose system string."""
    tools: list[Tool] = []
    for span in iter_balanced_spans(system):
        try:
            payload = json.loads(span)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and isinstance(payload.get("name"), str):
            params = payload.get("parameters") or {"type": "object", "properties": {}}
            tools.append(
                Tool(name=payload["name"], description=payload.get("description", ""), parameters=params)
            )
    return tools


def parse_call(blob: str) -> ToolCall | None:
    """Parse one ``<functioncall>`` payload, valid JSON or Glaive's quoted form."""
    blob = blob.strip()
    if not blob:
        return None

    # The 3.4% that are genuine JSON.
    try:
        payload = json.loads(blob)
    except json.JSONDecodeError:
        payload = None

    if isinstance(payload, dict) and isinstance(payload.get("name"), str):
        return ToolCall(name=payload["name"], arguments=_coerce_arguments(payload.get("arguments")))

    # The 96.6% with single-quoted `arguments`.
    match = NAME_AND_ARGS.search(blob)
    if not match:
        return None

    name, raw_args = match.group(1), match.group(2).strip()
    if len(raw_args) >= 2 and raw_args[0] == raw_args[-1] == "'":
        raw_args = raw_args[1:-1]
    return ToolCall(name=name, arguments=_coerce_arguments(raw_args))


def _coerce_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def iter_turns(chat: str) -> Iterator[tuple[str, str]]:
    """Yield ``(role, content)`` pairs from Glaive's single conversation string."""
    parts = TURN_SPLIT.split(chat)
    # split() leads with whatever preceded the first marker; drop it.
    for role, content in zip(parts[1::2], parts[2::2]):
        yield role, content.replace(END_TOKEN, "").strip()


def categorise(n_calls: int, n_tools: int) -> Category:
    if n_calls == 0:
        return Category.IRRELEVANCE
    if n_calls > 1:
        return Category.PARALLEL
    return Category.SIMPLE if n_tools <= 1 else Category.MULTIPLE


def load_record(record: dict[str, str], index: int) -> ToolCallExample | None:
    """Convert one Glaive record into a single-turn training example.

    Returns None when the record cannot be used: no tools offered, no user turn,
    no assistant reply, or a call payload that would not parse.
    """
    tools = parse_tools(record.get("system", ""))
    if not tools:
        # ~31% of Glaive offers no functions at all; that is a different task.
        return None

    turns = list(iter_turns(record.get("chat", "")))
    user = next((c for role, c in turns if role == "USER"), None)
    assistant = next((c for role, c in turns if role == "ASSISTANT"), None)
    if not user or assistant is None:
        return None

    blobs = CALL_BLOCK.findall(assistant)
    calls = [c for c in (parse_call(b) for b in blobs) if c is not None]
    if blobs and not calls:
        # A call was attempted but unparseable — training on it would teach noise.
        return None

    return ToolCallExample(
        id=f"glaive-{index}",
        messages=[{"role": "user", "content": user}],
        tools=tools,
        expected=[GoldCall.from_call(c) for c in calls],
        category=categorise(len(calls), len(tools)),
        source="glaive",
        meta={"n_turns": len(turns)},
    )


def load_examples(path: str | Path, limit: int | None = None) -> Iterator[ToolCallExample]:
    """Stream usable training examples from the Glaive JSON dump."""
    with Path(path).open(encoding="utf-8") as fh:
        records = json.load(fh)

    produced = 0
    for index, record in enumerate(records):
        example = load_record(record, index)
        if example is None:
            continue
        yield example
        produced += 1
        if limit is not None and produced >= limit:
            return
