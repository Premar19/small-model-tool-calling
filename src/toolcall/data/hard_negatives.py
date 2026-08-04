"""Synthesising hard abstention examples.

The first fine-tune improved every callable category and then drove the
false-call rate from 24% to 82%: on 57 of 99 irrelevance cases the base model
correctly declined and the tuned model fired a call. The cause was not the
*quantity* of abstention data — that was capped at 30% of the mix — but its
*difficulty*. Glaive's refusals are obvious ("book me a flight" offered only a
currency converter), while BFCL's are near-misses: tools that look like they
ought to work and cannot do the specific thing asked.

A hard negative is built by taking a request the model *can* satisfy and
removing the tool that satisfies it, leaving the distractors behind. What
remains is plausible, topically related, and unanswerable — which is exactly the
shape of the cases the tuned model got wrong.

The tool count is topped back up from a donor pool. Without that, hard negatives
would systematically carry fewer tools than callable examples, and the model
could learn the shortcut "few tools means decline" rather than the intended
"nothing here fits".
"""

from __future__ import annotations

import random
from typing import Iterable, Sequence

from toolcall.data.schemas import Category, Tool, ToolCallExample

MIN_TOOLS = 2


def donor_tools(examples: Iterable[ToolCallExample], limit: int = 5000) -> list[Tool]:
    """Collect a pool of tools to top up hard negatives with."""
    seen: dict[str, Tool] = {}
    for example in examples:
        for tool in example.tools:
            if tool.name not in seen:
                seen[tool.name] = tool
                if len(seen) >= limit:
                    return list(seen.values())
    return list(seen.values())


def make_hard_negative(
    example: ToolCallExample,
    donors: Sequence[Tool],
    rng: random.Random,
    min_tools: int = MIN_TOOLS,
) -> ToolCallExample | None:
    """Turn a callable example into an unanswerable one.

    Returns None when the example cannot yield a clean negative — no expected
    calls to remove, or no donors available to restore the tool count.
    """
    if example.is_abstention or not example.expected:
        return None

    gold_names = {gold.name for gold in example.expected}
    remaining = [tool for tool in example.tools if tool.name not in gold_names]

    if len(remaining) == len(example.tools):
        # Nothing was removed — the gold call names a tool that was never
        # offered, so this example was already inconsistent. Skip it.
        return None

    present = {tool.name for tool in remaining}
    attempts = 0
    while len(remaining) < min_tools and donors and attempts < 50:
        attempts += 1
        candidate = donors[rng.randrange(len(donors))]
        if candidate.name in gold_names or candidate.name in present:
            continue
        remaining.append(candidate)
        present.add(candidate.name)

    if len(remaining) < min_tools:
        return None

    rng.shuffle(remaining)

    return ToolCallExample(
        id=f"{example.id}-hardneg",
        messages=[dict(m) for m in example.messages],
        tools=remaining,
        expected=[],  # the correct behaviour is now to call nothing
        category=Category.IRRELEVANCE,
        source=f"{example.source}-hardneg",
        meta={
            "derived_from": example.id,
            "removed_tools": sorted(gold_names),
        },
    )


def generate(
    callable_examples: Sequence[ToolCallExample],
    n: int,
    donors: Sequence[Tool],
    seed: int = 42,
) -> list[ToolCallExample]:
    """Build up to `n` hard negatives from callable examples.

    Sources are shuffled so negatives are not drawn from one category or one
    upstream dataset, which would make them trivially separable.
    """
    rng = random.Random(seed)
    pool = list(callable_examples)
    rng.shuffle(pool)

    negatives: list[ToolCallExample] = []
    for example in pool:
        if len(negatives) >= n:
            break
        negative = make_hard_negative(example, donors, rng)
        if negative is not None:
            negatives.append(negative)
    return negatives
