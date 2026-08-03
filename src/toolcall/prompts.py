"""Turning an example into model input.

Two paths, because the comparison has to be fair:

`chat_template`
    Hand the tools to `tokenizer.apply_chat_template(..., tools=[...])` and let
    the model's own tool syntax apply. This is how Qwen2.5 and Llama 3.x are
    meant to be used, and evaluating them any other way understates them.

`explicit`
    Serialise the tools into a system prompt by hand. Needed for models whose
    template has no tool support, and used for the API baselines so every model
    sees the same instruction.

The fine-tuned model is trained on whichever path its base model uses at
evaluation time, so training and inference never disagree on format.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from toolcall.data.schemas import GoldCall, Tool, ToolCall, ToolCallExample

SYSTEM_PROMPT = """You are a function-calling assistant. You are given a set of tools. \
Decide whether any of them answer the user's request.

If one or more tools apply, reply with ONLY a JSON array of calls and nothing else:
[{"name": "tool_name", "arguments": {"param": "value"}}]

Rules:
- Use only the tools listed below, and only parameters defined in their schemas.
- Supply every required parameter. Omit optional ones you have no value for.
- Respect each parameter's declared type: send numbers as numbers, not strings.
- If no tool applies, or the request is outside what the tools can do, reply with \
a short sentence saying so. Do not invent a tool and do not guess arguments."""


def render_tools(tools: Sequence[Tool]) -> str:
    """Serialise tool schemas for the explicit prompt path."""
    return json.dumps([t.to_openai() for t in tools], indent=2, ensure_ascii=False)


def build_messages(example: ToolCallExample, style: str = "explicit") -> list[dict[str, str]]:
    """Build the chat messages for an example.

    With `style="chat_template"` the tools are omitted here and passed to the
    tokenizer separately; with `style="explicit"` they are inlined into a system
    turn. Any system turn already present in the example is preserved and the
    tool instructions are appended to it.
    """
    messages = [dict(m) for m in example.messages]

    if style == "chat_template":
        return messages

    if style != "explicit":
        raise ValueError(f"unknown prompt style: {style!r}")

    tool_block = f"{SYSTEM_PROMPT}\n\nAvailable tools:\n{render_tools(example.tools)}"

    if messages and messages[0].get("role") == "system":
        messages[0]["content"] = f"{messages[0]['content'].rstrip()}\n\n{tool_block}"
    else:
        messages.insert(0, {"role": "system", "content": tool_block})

    return messages


def render_target(expected: Sequence[GoldCall], abstention_text: str = "No available tool can answer this request.") -> str:
    """The training target for an example.

    Calls are emitted as a JSON array so the format matches what `SYSTEM_PROMPT`
    asks for; abstentions get a fixed sentence, which keeps the model from
    learning to pad refusals with invented detail.
    """
    if not expected:
        return abstention_text

    calls: list[dict[str, Any]] = [gold.canonical().to_dict() for gold in expected]
    return json.dumps(calls, ensure_ascii=False)


def render_calls(calls: Sequence[ToolCall]) -> str:
    """Serialise concrete calls the same way `render_target` does."""
    return json.dumps([c.to_dict() for c in calls], ensure_ascii=False)
