"""The interface every model under evaluation implements.

`Generation.calls` is the one field worth explaining. A model with native tool
support (the API baseline, or a local model whose chat template emits tool
blocks the tokenizer can decode) returns already-structured calls, and running
those through the text parser would only add a way to lose them. A model that
emits free text returns ``calls=None``, and the harness parses. Either way the
scoring path downstream is identical.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from toolcall.data.schemas import ToolCall, ToolCallExample


@dataclass
class Generation:
    """One model's response to one example."""

    text: str = ""
    calls: list[ToolCall] | None = None  # None => parse `text` instead
    latency_s: float | None = None
    output_tokens: int | None = None
    stop_reason: str | None = None
    error: str | None = None  # set when the request failed outright
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return self.error is not None


@runtime_checkable
class Generator(Protocol):
    """Anything that can answer an example."""

    name: str

    def generate(self, example: ToolCallExample) -> Generation: ...
