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

import re
import time

import anthropic

from toolcall.data.schemas import ToolCall, ToolCallExample
from toolcall.eval.parser import ParseStatus, parse_tool_calls
from toolcall.models.base import Generation

# The local models are told to emit a JSON array, because they have no other
# way to express a call. Sending that same instruction to the API is actively
# harmful: Opus 5 follows it literally and writes the array as *text* instead of
# using the native tool-use mechanism, so every correct answer arrives in a form
# the generator does not read and scores as an abstention. Haiku 4.5 ignored the
# instruction and called natively — the same prompt produced opposite behaviour
# across two models, and the resulting comparison would have been meaningless.
#
# The API is therefore given the task and the abstention rule only, and left to
# use tools the way it is designed to.
API_SYSTEM_PROMPT = """You are a function-calling assistant. Use the provided tools when they can \
answer the user's request.

If no available tool can answer the request, or the request is outside what the tools can do, \
reply with a short sentence saying so. Do not invent a tool and do not guess arguments."""

# Room for thinking plus the call itself — max_tokens caps their sum.
DEFAULT_MAX_TOKENS = 8192

# The API restricts tool names to this pattern. BFCL's do not comply: names like
# `market_performance.get_data` and `train_ticket.buy` contain dots, and roughly
# a third of the evaluation set offers at least one. Sent unmodified they return
# a 400, and because failed requests are excluded from the denominator, the run
# would have reported a clean-looking accuracy computed only over examples with
# dot-free tool names — a biased subset, silently.
_NAME_PATTERN = re.compile(r"[^a-zA-Z0-9_-]")
_MAX_NAME_LEN = 128


def sanitise_tool_names(tools) -> tuple[list[dict], dict[str, str]]:
    """Render tools for the API, returning payloads and a name-reversal map.

    The mapping must be reversible: predictions are scored against BFCL's
    original dotted names, so every returned call is translated back before it
    reaches the matcher. Collisions after substitution are resolved with a
    numeric suffix so the map stays one-to-one.
    """
    payloads: list[dict] = []
    reverse: dict[str, str] = {}
    used: set[str] = set()

    for tool in tools:
        safe = _NAME_PATTERN.sub("_", tool.name)[:_MAX_NAME_LEN] or "tool"
        base, counter = safe, 1
        while safe in used:
            counter += 1
            suffix = f"_{counter}"
            safe = f"{base[: _MAX_NAME_LEN - len(suffix)]}{suffix}"
        used.add(safe)
        reverse[safe] = tool.name
        payloads.append(
            {
                "name": safe,
                "description": tool.description,
                "input_schema": tool.parameters or {"type": "object", "properties": {}},
            }
        )

    return payloads, reverse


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
        tool_payloads, reverse_names = sanitise_tool_names(example.tools)
        kwargs = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": API_SYSTEM_PROMPT,
            "tools": tool_payloads,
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
                # Translate back to the dataset's original name before scoring.
                original = reverse_names.get(block.name, block.name)
                calls.append(ToolCall(name=original, arguments=dict(block.input or {})))
            elif block.type == "text":
                texts.append(block.text)

        text = "\n".join(texts)
        if not calls and text.strip():
            # Safety net: a model may still answer in prose despite native tools
            # being available. Parsing it keeps a correct answer from being
            # recorded as an abstention. Names come back sanitised, so they are
            # mapped through the same reversal as native calls.
            parsed = parse_tool_calls(text)
            if parsed.status is ParseStatus.OK:
                calls = [
                    ToolCall(name=reverse_names.get(c.name, c.name), arguments=c.arguments)
                    for c in parsed.calls
                ]

        return Generation(
            text=text,
            calls=calls,
            latency_s=latency,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason,
            meta={
                "input_tokens": response.usage.input_tokens,
                "model": response.model,
            },
        )
