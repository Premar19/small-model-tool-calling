"""Build the training set: convert, decontaminate, rebalance.

    python scripts/build_train.py --out data/train/glaive.jsonl

Rebalancing exists because Glaive is 51.8% abstention. Trained on the raw mix, a
model learns that refusing is usually right — accuracy on the irrelevance split
goes up while the model gets less useful. `--max-abstention` caps that share;
the cap itself is an ablation worth running.

Decontamination against the evaluation set is mandatory, not a flag. Leakage
invalidates every downstream number, so it runs on every build and prints its
result even when nothing is found.
"""

from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toolcall.data.decontaminate import check, filter_leaked  # noqa: E402
from toolcall.data.glaive import load_examples  # noqa: E402
from toolcall.data.schemas import Category, ToolCallExample, read_jsonl, write_jsonl  # noqa: E402


def rebalance(
    examples: list[ToolCallExample], max_abstention: float, seed: int
) -> tuple[list[ToolCallExample], int]:
    """Cap the abstention share by downsampling, leaving other categories intact."""
    abstentions = [e for e in examples if e.is_abstention]
    callable_examples = [e for e in examples if not e.is_abstention]

    if not callable_examples or max_abstention >= 1.0:
        return examples, 0

    # Solve share = keep / (keep + callable) for keep.
    allowed = int(len(callable_examples) * max_abstention / (1.0 - max_abstention))
    if len(abstentions) <= allowed:
        return examples, 0

    rng = random.Random(seed)
    rng.shuffle(abstentions)
    kept = abstentions[:allowed]
    dropped = len(abstentions) - allowed

    merged = callable_examples + kept
    rng.shuffle(merged)
    return merged, dropped


def summarise(examples: list[ToolCallExample]) -> str:
    counts: collections.Counter[str] = collections.Counter(e.category.value for e in examples)
    total = len(examples) or 1
    lines = []
    for category in Category:
        if counts[category.value]:
            n = counts[category.value]
            lines.append(f"  {category.value:<14} {n:>6}  ({n / total:.1%})")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--glaive", default="data/raw/glaive/glaive-function-calling-v2.json")
    parser.add_argument("--eval", default="data/eval/bfcl.jsonl", help="Evaluation set to decontaminate against")
    parser.add_argument("--out", default="data/train/glaive.jsonl")
    parser.add_argument("--val-out", default="data/train/glaive_val.jsonl")
    parser.add_argument("--val-frac", type=float, default=0.02, help="Held-out slice for training-time eval")
    parser.add_argument("--max-abstention", type=float, default=0.30, help="Cap on the abstention share")
    parser.add_argument("--limit", type=int, help="Cap total examples (for quick runs)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"converting {args.glaive}")
    examples = list(load_examples(args.glaive))
    print(f"  {len(examples)} usable examples")
    print(summarise(examples))

    evaluation = list(read_jsonl(args.eval))
    report = check(examples, evaluation)
    print(f"\n{report.format()}")

    if not report.clean:
        examples, removed = filter_leaked(examples, evaluation)
        print(f"  removed {removed} leaked training examples")

    examples, dropped = rebalance(examples, args.max_abstention, args.seed)
    if dropped:
        print(f"\nrebalanced: dropped {dropped} abstention examples (cap {args.max_abstention:.0%})")

    if args.limit:
        examples = examples[: args.limit]

    rng = random.Random(args.seed)
    rng.shuffle(examples)
    n_val = max(1, int(len(examples) * args.val_frac))
    val, train = examples[:n_val], examples[n_val:]

    write_jsonl(args.out, train)
    write_jsonl(args.val_out, val)

    print(f"\nwrote {len(train)} train -> {args.out}")
    print(f"wrote {len(val)} val   -> {args.val_out}")
    print("\nfinal training mix:")
    print(summarise(train))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
