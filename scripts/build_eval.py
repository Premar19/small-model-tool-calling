"""Download BFCL and convert it into the internal evaluation format.

    python scripts/build_eval.py --out data/eval/bfcl.jsonl

Validates the converted schemas on the way out: any type name that is not valid
JSON Schema would be rejected by the API baseline at request time, turning a
data-prep bug into what looks like a model failure.
"""

from __future__ import annotations

import argparse
import collections
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toolcall.data.bfcl import AST_SPLITS, load_all  # noqa: E402
from toolcall.data.schemas import Tool, write_jsonl  # noqa: E402

REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
VALID_TYPES = {"string", "integer", "number", "boolean", "array", "object", "null"}


def download(raw_dir: Path) -> None:
    from huggingface_hub import hf_hub_download

    raw_dir.mkdir(parents=True, exist_ok=True)
    wanted = [f"BFCL_v3_{s}.json" for s in AST_SPLITS]
    wanted += [f"possible_answer/BFCL_v3_{s}.json" for s in AST_SPLITS if "irrelevance" not in s]

    for name in wanted:
        target = raw_dir / name.replace("possible_answer/", "answer_")
        if target.exists():
            continue
        cached = hf_hub_download(REPO, name, repo_type="dataset")
        shutil.copy(cached, target)
        print(f"  downloaded {target.name}")


def invalid_types(tool: Tool) -> list[str]:
    """Collect any non-JSON-Schema type names left in a tool's parameters."""
    found: list[str] = []

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "type" and isinstance(value, str) and value not in VALID_TYPES:
                    found.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(tool.parameters)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", default="data/raw/bfcl")
    parser.add_argument("--out", default="data/eval/bfcl.jsonl")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    raw_dir = Path(args.raw_dir)
    if not args.skip_download:
        print(f"downloading {REPO} -> {raw_dir}")
        download(raw_dir)

    skipped: list[str] = []
    examples = list(load_all(raw_dir, on_missing="skip", skipped=skipped))
    if not examples:
        raise SystemExit(f"no examples found in {raw_dir} — run without --skip-download")

    if skipped:
        # Loud, never silent: a dropped example changes the denominator.
        print(f"\nWARNING: skipped {len(skipped)} example(s) with no gold answer:")
        for example_id in skipped:
            print(f"  {example_id}")

    bad: collections.Counter[str] = collections.Counter()
    for example in examples:
        for tool in example.tools:
            bad.update(invalid_types(tool))
    if bad:
        raise SystemExit(f"invalid JSON Schema types survived conversion: {dict(bad)}")

    written = write_jsonl(args.out, examples)

    by_category: collections.Counter[str] = collections.Counter()
    by_split: collections.Counter[str] = collections.Counter()
    for example in examples:
        by_category[example.category.value] += 1
        by_split[example.meta.get("split", "?")] += 1

    print(f"\nwrote {written} examples to {args.out}")
    print("\nby category:")
    for name, count in sorted(by_category.items()):
        print(f"  {name:<14} {count:>5}")
    print("\nby split:")
    for name, count in sorted(by_split.items()):
        print(f"  {name:<34} {count:>5}")

    calls = sum(len(e.expected) for e in examples)
    print(f"\nschema types: all valid | total expected calls: {calls}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
