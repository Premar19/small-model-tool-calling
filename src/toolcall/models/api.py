"""Frontier-model baseline via the Anthropic API.

This is the number the fine-tuned model is measured against, so the comparison
has to be honest in both directions: the API model gets *native* tool use — its
own tool-calling format, structured `tool_use` blocks, no prompt-format
handicap — which is how anyone would actually deploy it. Making it play the
JSON-in-a-text-box game the small models play would flatter the fine-tune.

Two model-specific notes, both deliberate:

Thinking is left on (the default on Opus 5). Disabling it is tempting for cost
and latency parity, but on this model a disabled-thinking request occasionally
writes a tool call into the visible text instead of emitting a `tool_use` block
— the turn succeeds, the call never happens, and nothing errors. That failure
would land in the results as a wrong answer rather than a configuration bug, so
`max_tokens` is sized to cover thinking plus the call instead.

`stop_reason` is checked before `content` is read. Safety classifiers can
decline a request with a successful HTTP 200 and an empty content list;
indexing into it blind would crash the run partway through an eval sweep.
"""

from __future__ import annotations

import time

import anthropic

from toolcall.data.schemas import ToolCall, ToolCallExample
from toolcall.models.base import Generation
from toolcall.prompts import SYSTEM_PROMPT

# Room for thinking plus the call itself — max_tokens caps their sum.
DEFAULT_MAX_TOKENS = 8192


class AnthropicGenerator:
    """Baseline generator using the Messages API with native tool use."""

    def __init__(
        self,
        model: str = "claude-opus-5",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        effort: str | None = None,
        client: anthropic.Anthropic | None = None,
        name: str | None = None,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self.effort = effort
        self.client = client or anthropic.Anthropic()
        self.name = name or f"api:{model}"

    def generate(self, example: ToolCallExample) -> Generation:
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": SYSTEM_PROMPT,
            # The Messages API takes `input_schema`, not the OpenAI-style nested
            # `parameters` that `Tool.to_openai()` produces.
            "tools": [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.parameters or {"type": "object", "properties": {}},
                }
                for t in example.tools
            ],
            "messages": [m for m in example.messages if m.get("role") != "system"],
        }
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}

        started = time.perf_counter()
        try:
            response = self.client.messages.create(**kwargs)
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as exc:
            return Generation(latency_s=time.perf_counter() - started, error=f"{type(exc).__name__}: {exc}")
        latency = time.perf_counter() - started

        # Classifier declines return HTTP 200 with empty or partial content.
        if response.stop_reason == "refusal":
            return Generation(
                calls=[],
                latency_s=latency,
                stop_reason="refusal",
                output_tokens=response.usage.output_tokens,
                meta={"refusal": True},
            )

        calls: list[ToolCall] = []
        texts: list[str] = []
        for block in response.content:
            if block.type == "tool_use":
                calls.append(ToolCall(name=block.name, arguments=dict(block.input or {})))
            elif block.type == "text":
                texts.append(block.text)

        return Generation(
            text="\n".join(texts),
            calls=calls,
            latency_s=latency,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason,
            meta={
                "input_tokens": response.usage.input_tokens,
                "model": response.model,
            },
        )
