"""Loading the Berkeley Function Calling Leaderboard into the internal format.

BFCL ships prompts and gold answers as separate files keyed by id, with the gold
answers already in the "list of acceptable values per argument" form that
`GoldCall` models. Two things need real work on the way in:

**Type names are Python-ish, not JSON Schema.** BFCL writes ``"dict"`` where
JSON Schema says ``"object"``, plus ``float``, ``tuple`` and ``any``. Passed
through untouched these break tokenizer chat templates and are rejected outright
by the Anthropic API, so a model would score zero for reasons that have nothing
to do with tool calling. `normalise_schema` rewrites them recursively.

**Irrelevance splits have no answer file.** Their absence *is* the label: the
correct behaviour is to call nothing, so `expected` is empty and the example is
scored on abstention.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

from toolcall.data.schemas import Category, GoldCall, Tool, ToolCallExample

# BFCL's type vocabulary → JSON Schema. `any` maps to None, meaning "emit no
# type key at all" — JSON Schema has no `any`, and an absent type is unconstrained.
TYPE_MAP: dict[str, str | None] = {
    "dict": "object",
    "float": "number",
    "tuple": "array",
    "any": None,
    "string": "string",
    "integer": "integer",
    "boolean": "boolean",
    "array": "array",
    "number": "number",
    "object": "object",
    "null": "null",
}

# Which split each file belongs to. `parallel_multiple` is PARALLEL because the
# defining property being measured is emitting more than one call.
CATEGORIES: dict[str, Category] = {
    "simple": Category.SIMPLE,
    "live_simple": Category.SIMPLE,
    "multiple": Category.MULTIPLE,
    "live_multiple": Category.MULTIPLE,
    "parallel": Category.PARALLEL,
    "live_parallel": Category.PARALLEL,
    "parallel_multiple": Category.PARALLEL,
    "live_parallel_multiple": Category.PARALLEL,
    "irrelevance": Category.IRRELEVANCE,
    "live_irrelevance": Category.IRRELEVANCE,
}

AST_SPLITS = tuple(CATEGORIES)


# Keys whose value is itself a schema.
SCHEMA_KEYS = ("items", "additionalProperties", "not")
# Keys whose value is a *map* of schemas — recursing into the map itself would
# leave the schemas underneath untouched.
SCHEMA_MAP_KEYS = ("properties", "$defs", "definitions")
# Keys whose value is a list of schemas.
SCHEMA_LIST_KEYS = ("anyOf", "oneOf", "allOf", "prefixItems")


def normalise_schema(node: Any) -> Any:
    """Rewrite a BFCL parameter schema into valid JSON Schema, recursively."""
    if isinstance(node, list):
        return [normalise_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "type" and isinstance(value, str):
            mapped = TYPE_MAP.get(value, value)
            if mapped is not None:  # `any` drops the constraint entirely
                out[key] = mapped
        elif key in SCHEMA_MAP_KEYS and isinstance(value, dict):
            out[key] = {name: normalise_schema(schema) for name, schema in value.items()}
        elif key in SCHEMA_KEYS and isinstance(value, dict):
            out[key] = normalise_schema(value)
        elif key in SCHEMA_LIST_KEYS and isinstance(value, list):
            out[key] = [normalise_schema(item) for item in value]
        else:
            out[key] = value
    return out


def load_tool(raw: dict[str, Any]) -> Tool:
    params = normalise_schema(raw.get("parameters") or {})
    # A tool with no properties still needs a well-formed object schema.
    if "type" not in params:
        params["type"] = "object"
    params.setdefault("properties", {})
    return Tool(name=raw["name"], description=raw.get("description", ""), parameters=params)


def load_gold(entries: list[dict[str, Any]]) -> list[GoldCall]:
    """Convert BFCL's ``ground_truth`` into `GoldCall`s.

    Each entry is a single-key dict mapping the function name to its argument
    map, where every value is already a list of acceptable values.
    """
    calls: list[GoldCall] = []
    for entry in entries:
        for name, arguments in entry.items():
            calls.append(
                GoldCall(
                    name=name,
                    arguments={k: (v if isinstance(v, list) else [v]) for k, v in (arguments or {}).items()},
                )
            )
    return calls


def _read_json_rows(path: Path) -> list[dict[str, Any]]:
    """BFCL files are JSON Lines despite the .json extension."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_split(
    prompt_path: str | Path,
    answer_path: str | Path | None,
    category: Category,
    on_missing: str = "raise",
    skipped: list[str] | None = None,
) -> Iterator[ToolCallExample]:
    """Load one BFCL split, joining prompts to gold answers by id.

    `on_missing` decides what happens to a callable example with no gold answer.
    The default raises, because a silent drop shrinks the denominator and
    inflates accuracy. `"skip"` omits the example and appends its id to
    `skipped`, so the loss is counted and reportable rather than invisible.

    BFCL v3 has one known instance: in `live_multiple`, record 1052 is
    ``live_multiple_1052-79-0`` in the prompt file and ``live_multiple_1052-279-0``
    in the answer file — the same example with a mistyped id upstream. That is
    why a full load reports 3472 rather than 3473 examples.
    """
    if on_missing not in ("raise", "skip"):
        raise ValueError(f"on_missing must be 'raise' or 'skip', got {on_missing!r}")

    prompt_path = Path(prompt_path)
    answers: dict[str, list[dict[str, Any]]] = {}
    if answer_path is not None and Path(answer_path).exists():
        answers = {r["id"]: r.get("ground_truth", []) for r in _read_json_rows(Path(answer_path))}

    for row in _read_json_rows(prompt_path):
        example_id = row["id"]

        if category is not Category.IRRELEVANCE and example_id not in answers:
            if on_missing == "raise":
                raise KeyError(f"{example_id} has no ground truth in {answer_path}")
            if skipped is not None:
                skipped.append(example_id)
            continue

        # `question` is a list of turn-lists (the multi-turn wrapper). The AST
        # splits are single-turn, so flattening recovers the message list.
        messages = [dict(m) for turn in row["question"] for m in turn]

        yield ToolCallExample(
            id=example_id,
            messages=messages,
            tools=[load_tool(f) for f in row.get("function", [])],
            expected=load_gold(answers.get(example_id, [])),
            category=category,
            source="bfcl",
            meta={"split": prompt_path.stem},
        )


def load_all(
    raw_dir: str | Path,
    splits: tuple[str, ...] = AST_SPLITS,
    on_missing: str = "raise",
    skipped: list[str] | None = None,
) -> Iterator[ToolCallExample]:
    """Load every requested split from a directory of downloaded BFCL files."""
    raw_dir = Path(raw_dir)
    for split in splits:
        prompt_path = raw_dir / f"BFCL_v3_{split}.json"
        if not prompt_path.exists():
            continue
        answer_path = raw_dir / f"answer_BFCL_v3_{split}.json"
        yield from load_split(
            prompt_path, answer_path, CATEGORIES[split], on_missing=on_missing, skipped=skipped
        )
