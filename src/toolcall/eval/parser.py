"""Extract structured tool calls from free-form model output.

Small models are inconsistent about how they emit calls, and an evaluation that
only understands one format silently scores format drift as a wrong answer. This
parser accepts the four shapes that actually show up:

    1. ``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``  (Qwen native)
    2. a fenced ```json block
    3. a bare JSON object or array, possibly buried in prose
    4. Python-style calls: ``[get_weather(city="NYC")]``            (xLAM / BFCL)

The distinction between EMPTY and MALFORMED matters: abstaining is the *correct*
behaviour on the irrelevance split, so "produced no call" must not be conflated
with "tried to produce a call and mangled it".
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator

from toolcall.data.schemas import ToolCall

TOOL_CALL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
FENCED_BLOCK = re.compile(r"```(?:json|python|tool_code)?\s*\n(.*?)```", re.DOTALL)

# Signals that the model was *trying* to emit a call. Used to tell a clean
# abstention apart from a botched call.
_ATTEMPT_MARKERS = (
    re.compile(r"<tool_call>|</tool_call>|<function", re.IGNORECASE),
    re.compile(r"```"),
    re.compile(r'["\']name["\']\s*:'),
    re.compile(r'["\']arguments["\']\s*:|["\']parameters["\']\s*:'),
    # An identifier applied directly to a non-empty argument list. The absence of
    # a space before "(" keeps ordinary prose — "the function (see above)" — from
    # being read as an attempted call.
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_.]*\(\s*[^)\s]"),
)


class ParseStatus(str, Enum):
    OK = "ok"  # at least one call recovered
    EMPTY = "empty"  # no call, and no sign one was attempted — an abstention
    MALFORMED = "malformed"  # a call was clearly attempted but could not be parsed


@dataclass
class ParseResult:
    calls: list[ToolCall] = field(default_factory=list)
    status: ParseStatus = ParseStatus.EMPTY
    raw: str = ""

    def __bool__(self) -> bool:
        return self.status is ParseStatus.OK


def parse_tool_calls(text: str) -> ParseResult:
    """Recover tool calls from raw model output."""
    if text is None:
        return ParseResult(status=ParseStatus.EMPTY, raw="")

    stripped = text.strip()
    if not stripped:
        return ParseResult(status=ParseStatus.EMPTY, raw=text)

    for extract in (_from_tagged, _from_fenced, _from_loose_json, _from_python_calls):
        calls = extract(stripped)
        if calls:
            return ParseResult(calls=calls, status=ParseStatus.OK, raw=text)

    attempted = any(marker.search(stripped) for marker in _ATTEMPT_MARKERS)
    return ParseResult(status=ParseStatus.MALFORMED if attempted else ParseStatus.EMPTY, raw=text)


def _from_tagged(text: str) -> list[ToolCall]:
    """Qwen-style ``<tool_call>`` blocks, one call per block."""
    calls: list[ToolCall] = []
    for body in TOOL_CALL_TAG.findall(text):
        calls.extend(_calls_from_json_text(body))
    return calls


def _from_fenced(text: str) -> list[ToolCall]:
    """Fenced code blocks — JSON inside, or Python-style calls."""
    calls: list[ToolCall] = []
    for body in FENCED_BLOCK.findall(text):
        found = _calls_from_json_text(body) or _from_python_calls(body)
        calls.extend(found)
    return calls


def _from_loose_json(text: str) -> list[ToolCall]:
    """Balanced JSON objects/arrays anywhere in the text, including inside prose."""
    calls: list[ToolCall] = []
    for candidate in _iter_balanced_spans(text):
        calls.extend(_calls_from_json_text(candidate))
    return calls


def _from_python_calls(text: str) -> list[ToolCall]:
    """``[fn(a=1), fn2(b="x")]`` or a single ``fn(a=1)``, parsed via `ast`.

    Uses the AST rather than a regex so nested literals and quoted commas do not
    break argument splitting. Only keyword arguments with literal values are
    accepted — a tool call cannot legitimately contain anything else.
    """
    calls: list[ToolCall] = []
    for snippet in _iter_python_call_spans(text):
        try:
            tree = ast.parse(snippet, mode="eval")
        except SyntaxError:
            continue

        nodes = tree.body.elts if isinstance(tree.body, (ast.List, ast.Tuple)) else [tree.body]
        for node in nodes:
            call = _call_from_ast(node)
            if call is not None:
                calls.append(call)
    return calls


def _call_from_ast(node: ast.AST) -> ToolCall | None:
    if not isinstance(node, ast.Call):
        return None

    name = _dotted_name(node.func)
    if not name or node.args:  # positional args are not representable as a tool call
        return None

    arguments: dict[str, Any] = {}
    for kw in node.keywords:
        if kw.arg is None:  # **kwargs
            return None
        try:
            arguments[kw.arg] = ast.literal_eval(kw.value)
        except (ValueError, SyntaxError):
            return None
    return ToolCall(name=name, arguments=arguments)


def _dotted_name(node: ast.AST) -> str | None:
    """Flatten ``a.b.c`` into a dotted string; tool names often contain dots."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else None
    return None


def _calls_from_json_text(text: str) -> list[ToolCall]:
    """Parse JSON text into calls, accepting an object or a list of objects."""
    text = text.strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return []
    return _calls_from_payload(payload)


def _calls_from_payload(payload: Any) -> list[ToolCall]:
    if isinstance(payload, list):
        calls: list[ToolCall] = []
        for item in payload:
            calls.extend(_calls_from_payload(item))
        return calls

    if not isinstance(payload, dict):
        return []

    # Some templates nest the call under "function" or wrap a list in "tool_calls".
    if "tool_calls" in payload and isinstance(payload["tool_calls"], list):
        return _calls_from_payload(payload["tool_calls"])
    if "function" in payload and isinstance(payload["function"], dict):
        payload = payload["function"]

    name = payload.get("name")
    if not isinstance(name, str) or not name:
        return []

    raw_args: Any = {}
    for key in ("arguments", "parameters", "args"):
        if key in payload:
            raw_args = payload[key]
            break

    # Some models double-encode the argument dict as a JSON string.
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args)
        except json.JSONDecodeError:
            raw_args = {}

    return [ToolCall(name=name, arguments=raw_args if isinstance(raw_args, dict) else {})]


def _iter_balanced_spans(text: str) -> Iterator[str]:
    """Yield top-level balanced ``{...}`` / ``[...]`` spans, ignoring brackets in strings."""
    for span, _start, _end in _iter_balanced_spans_with_pos(text):
        yield span


def _iter_balanced_spans_with_pos(text: str) -> Iterator[tuple[str, int, int]]:
    """As `_iter_balanced_spans`, but also reporting each span's character range."""
    openers = {"{": "}", "[": "]"}
    depth = 0
    start = -1
    expected_close = ""
    in_string = False
    quote = ""
    escaped = False

    for i, ch in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                in_string = False
            continue

        if ch in ('"', "'"):
            if depth > 0:
                in_string = True
                quote = ch
            continue

        if ch in openers:
            if depth == 0:
                start = i
                expected_close = openers[ch]
            depth += 1
        elif ch in ("}", "]") and depth > 0:
            depth -= 1
            if depth == 0:
                if ch == expected_close:
                    yield text[start : i + 1], start, i + 1
                start = -1


def _iter_python_call_spans(text: str) -> Iterator[str]:
    """Yield substrings that plausibly hold Python-style calls.

    Tries bracketed spans first (the ``[fn(...), fn(...)]`` form), then falls
    back to individual ``name(...)`` spans found anywhere in the text.

    Spans already covered by an earlier one are skipped, so the calls inside a
    bracketed list are not also yielded individually and counted twice.
    """
    consumed: list[tuple[int, int]] = []

    for span, start, end in _iter_balanced_spans_with_pos(text):
        if span.startswith("[") and "(" in span:
            consumed.append((start, end))
            yield span

    for match in re.finditer(r"\b[A-Za-z_][A-Za-z0-9_.]*\s*\(", text):
        start = match.start()
        if any(lo <= start < hi for lo, hi in consumed):
            continue
        span = _balanced_paren_span(text, start)
        if span:
            consumed.append((start, start + len(span)))
            yield span


def _balanced_paren_span(text: str, start: int) -> str | None:
    """Extract ``name(...)`` starting at `start`, respecting nesting and strings."""
    depth = 0
    in_string = False
    quote = ""
    escaped = False

    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                in_string = False
            continue

        if ch in ('"', "'") and depth > 0:
            in_string = True
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None
