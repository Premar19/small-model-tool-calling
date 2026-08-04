"""Evaluate a model on a tool-calling dataset.

    python scripts/run_eval.py --data data/fixtures/smoke.jsonl --model api
    python scripts/run_eval.py --data data/fixtures/smoke.jsonl \
        --model local --model-id Qwen/Qwen2.5-1.5B-Instruct
    python scripts/run_eval.py --data data/eval/bfcl.jsonl \
        --model local --model-id Qwen/Qwen2.5-1.5B-Instruct \
        --adapter checkpoints/qwen1.5b-r16

Writes per-example records and a summary under --out, so error analysis never
requires re-running a sweep.
"""

from __future__ import annotations

import argparse
import itertools
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toolcall.data.schemas import read_jsonl  # noqa: E402
from toolcall.eval.harness import evaluate_and_summarise  # noqa: E402
from toolcall.eval.metrics import format_summary, write_records, write_summary  # noqa: E402
from toolcall.prompts import select_exemplars  # noqa: E402


def build_generator(args: argparse.Namespace):
    if args.model == "api":
        from toolcall.models.api import AnthropicGenerator

        return AnthropicGenerator(model=args.model_id or "claude-opus-5", effort=args.effort)

    from toolcall.models.hf_local import HFGenerator

    if not args.model_id:
        raise SystemExit("--model-id is required for --model local")

    exemplars = []
    if args.fewshot:
        # Exemplars come from training data, never from the evaluation set.
        pool = list(itertools.islice(read_jsonl(args.fewshot_source), 5000))
        exemplars = select_exemplars(pool, args.fewshot, seed=args.seed or 0)
        print(f"few-shot: {args.fewshot} exemplars ({[e.category.value for e in exemplars]})")

    return HFGenerator(
        model_id=args.model_id,
        adapter_path=args.adapter,
        load_in_4bit=not args.no_quant,
        max_new_tokens=args.max_new_tokens,
        exemplars=exemplars,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="JSONL of ToolCallExample rows")
    parser.add_argument("--model", choices=["local", "api"], required=True)
    parser.add_argument("--model-id", help="HF model id, or Anthropic model name")
    parser.add_argument("--adapter", help="Path to a PEFT adapter to attach (local only)")
    parser.add_argument("--effort", help="Effort level for the API baseline")
    parser.add_argument("--no-quant", action="store_true", help="Load in bf16 instead of 4-bit")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--fewshot", type=int, default=0, help="Number of few-shot exemplars (local models)")
    parser.add_argument(
        "--fewshot-source",
        default="data/train/glaive.jsonl",
        help="Where exemplars are drawn from. Must be training data, not the eval set.",
    )
    parser.add_argument("--limit", type=int, help="Evaluate only N examples")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Shuffle seed applied before --limit. The dataset is ordered by split, so an "
        "unshuffled --limit would sample a single category. 0 disables shuffling.",
    )
    parser.add_argument("--out", default="outputs", help="Directory for records and summary")
    parser.add_argument("--tag", help="Run name; defaults to the generator's name")
    parser.add_argument("--dry-run", action="store_true", help="Load the data and exit without running a model")
    args = parser.parse_args()

    examples = list(read_jsonl(args.data))
    total = len(examples)
    if args.seed:
        random.Random(args.seed).shuffle(examples)
    if args.limit:
        examples = examples[: args.limit]
    print(f"loaded {len(examples)} of {total} examples from {args.data} (seed={args.seed})")

    if args.dry_run:
        by_category: dict[str, int] = {}
        for ex in examples:
            by_category[ex.category.value] = by_category.get(ex.category.value, 0) + 1
        for name, count in sorted(by_category.items()):
            print(f"  {name:<14} {count}")
        return 0

    generator = build_generator(args)
    tag = args.tag or generator.name.replace("/", "_").replace(":", "_")

    counter = itertools.count(1)

    def progress(record) -> None:
        i = next(counter)
        mark = "." if record.correct_strict else ("E" if record.error else "x")
        print(mark, end="", flush=True)
        if i % 50 == 0:
            print(f" {i}/{len(examples)}", flush=True)

    records, summary = evaluate_and_summarise(generator, examples, on_record=progress)
    print()

    out = Path(args.out) / tag
    write_records(out / "records.jsonl", records)
    write_summary(out / "summary.json", summary)

    print(format_summary(summary, title=generator.name))
    print(f"\nwrote {out / 'records.jsonl'} and {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
