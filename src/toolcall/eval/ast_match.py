"""Scoring a predicted tool call against its gold answer.

Follows BFCL's abstract-syntax matching: a call is correct when it names the
right function and every argument holds an acceptable value. It deliberately
does *not* execute anything, so scoring stays deterministic and offline.

Two knobs matter for honest reporting, both exposed via `MatchConfig`:

`strict_types`
    When on, ``"5"`` does not satisfy an integer parameter. Real APIs reject
    that, so strict is the headline number — but reporting lenient alongside it
    separates "picked the wrong value" from "picked the right value, wrong JSON
    type", which are different failures with different fixes.

`case_sensitive`
    String arguments are compared case-insensitively by default, since gold sets
    rarely enumerate every capitalisation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import permutations
from typing import Any, Sequence

from toolcall.data.schemas import GoldCall, Tool, ToolCall

# Above this many parallel calls, exhaustive matching gets expensive and greedy
# assignment is used instead. Real examples sit well below the threshold.
_EXHAUSTIVE_LIMIT = 7


@dataclass(frozen=True)
class MatchConfig:
    strict_types: bool = True
    case_sensitive: bool = False
    order_sensitive_lists: bool = True
    float_tolerance: float = 1e-6


DEFAULT_CONFIG = MatchConfig()


def call_matches(
    pred: ToolCall,
    gold: GoldCall,
    tool: Tool | None = None,
    config: MatchConfig = DEFAULT_CONFIG,
) -> bool:
    """True when `pred` is an acceptable realisation of `gold`."""
    if pred.name != gold.name:
        return False

    if not isinstance(pred.arguments, dict):
        return False

    # Arguments the model invented are a hard failure: they break real APIs.
    if set(pred.arguments) - set(gold.arguments):
        return False

    required = set(tool.required) if tool is not None else set()

    for param, accepted in gold.arguments.items():
        if param not in pred.arguments:
            # Omitted is fine only for an optional parameter the gold marks as
            # legitimately absent.
            if param in required or not _permits_omission(accepted):
                return False
            continue

        if not _matches_any(pred.arguments[param], accepted, config):
            return False

    return True


def example_matches(
    preds: Sequence[ToolCall],
    golds: Sequence[GoldCall],
    tools: Sequence[Tool] | None = None,
    config: MatchConfig = DEFAULT_CONFIG,
) -> bool:
    """True when the full set of predicted calls satisfies the full gold set.

    Order is not significant: parallel calls are independent, so any one-to-one
    assignment that satisfies every gold answer counts as correct.
    """
    if len(preds) != len(golds):
        return False
    if not golds:
        return True  # both empty — a correct abstention

    by_name = {t.name: t for t in (tools or [])}

    def ok(pred: ToolCall, gold: GoldCall) -> bool:
        return call_matches(pred, gold, by_name.get(gold.name), config)

    if len(golds) == 1:
        return ok(preds[0], golds[0])

    if len(golds) <= _EXHAUSTIVE_LIMIT:
        return any(
            all(ok(p, g) for p, g in zip(order, golds))
            for order in permutations(preds)
        )

    return _greedy_assignment(preds, golds, ok)


def _greedy_assignment(preds, golds, ok) -> bool:
    """Fallback for unusually wide parallel calls; exact enough at this size."""
    remaining = list(preds)
    for gold in golds:
        for i, pred in enumerate(remaining):
            if ok(pred, gold):
                remaining.pop(i)
                break
        else:
            return False
    return True


def _permits_omission(accepted: Sequence[Any]) -> bool:
    """BFCL marks an optional-and-omitted parameter with an empty-string option."""
    return any(value == "" or value is None for value in accepted)


def _matches_any(value: Any, accepted: Sequence[Any], config: MatchConfig) -> bool:
    return any(_values_equal(value, option, config) for option in accepted)


def _values_equal(pred: Any, gold: Any, config: MatchConfig) -> bool:
    # Booleans first: in Python ``True == 1``, which would let a bool satisfy an
    # integer parameter and vice versa.
    if isinstance(pred, bool) or isinstance(gold, bool):
        return isinstance(pred, bool) and isinstance(gold, bool) and pred == gold

    if pred is None or gold is None:
        return pred is None and gold is None

    if isinstance(gold, (int, float)) and isinstance(pred, (int, float)):
        return math.isclose(float(pred), float(gold), rel_tol=config.float_tolerance, abs_tol=config.float_tolerance)

    if isinstance(gold, str) and isinstance(pred, str):
        return _normalise_str(pred, config) == _normalise_str(gold, config)

    if isinstance(gold, (list, tuple)) and isinstance(pred, (list, tuple)):
        if len(pred) != len(gold):
            return False
        if config.order_sensitive_lists:
            return all(_values_equal(p, g, config) for p, g in zip(pred, gold))
        return _unordered_lists_equal(pred, gold, config)

    if isinstance(gold, dict) and isinstance(pred, dict):
        if set(pred) != set(gold):
            return False
        return all(_values_equal(pred[k], gold[k], config) for k in gold)

    # Types disagree. Under lenient matching, allow a numeric string to satisfy a
    # numeric parameter (and the reverse) — the value is right, the encoding is not.
    if not config.strict_types:
        coerced = _coerce_numeric(pred), _coerce_numeric(gold)
        if all(c is not None for c in coerced):
            return math.isclose(coerced[0], coerced[1], rel_tol=config.float_tolerance, abs_tol=config.float_tolerance)
        return _normalise_str(str(pred), config) == _normalise_str(str(gold), config)

    return False


def _unordered_lists_equal(pred: Sequence[Any], gold: Sequence[Any], config: MatchConfig) -> bool:
    remaining = list(gold)
    for item in pred:
        for i, candidate in enumerate(remaining):
            if _values_equal(item, candidate, config):
                remaining.pop(i)
                break
        else:
            return False
    return True


def _normalise_str(value: str, config: MatchConfig) -> str:
    value = value.strip()
    return value if config.case_sensitive else value.casefold()


def _coerce_numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None
