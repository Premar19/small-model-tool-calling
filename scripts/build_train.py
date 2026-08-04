"""Build the training set: convert, merge, decontaminate, rebalance.

    python scripts/build_train.py --out data/train/mix.jsonl

Glaive and xLAM are merged because neither is sufficient alone. Glaive supplies
abstention examples and has no parallel calls whatsoever; xLAM supplies parallel
calls and richer tool-selection pressure but contains no abstentions. The union
is the first mix that covers all four evaluation categories.

Rebalancing caps any category that would otherwise dominate. Glaive is 51.8%
abstention on its own, and a model trained on that learns that refusing is
usually right — accuracy on the irrelevance split rises while the model becomes
less useful. The caps are config, so "what mix is optimal" stays an ablation.

Decontamination against the evaluation set runs on every build rather than on
request, and prints its result even when nothing is found.
"""

from __future__ import annotations

import argparse
import collections
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from toolcall.data import glaive, xlam  # noqa: E402
from toolcall.data.decontaminate import check, filter_leaked  # noqa: E402
from toolcall.data.hard_negatives import donor_tools, generate  # noqa: E402
from toolcall.data.schemas import Category, ToolCallExample, read_jsonl, write_jsonl  # noqa: E402

# Only irrelevance is capped by default: at ~23% of the merged set, parallel
# needs no cap, and the callable categories are what the model is short of.
DEFAULT_CAPS = {Category.IRRELEVANCE: 0.30}


def cap_categories(
    examples: list[ToolCallExample], caps: dict[Category, float], seed: int
) -> tuple[list[ToolCallExample], dict[str, int]]:
    """Downsample any category exceeding its share cap."""
    rng = random.Random(seed)
    buckets: dict[Category, list[ToolCallExample]] = collections.defaultdict(list)
    for example in examples:
        buckets[example.category].append(example)
    for bucket in buckets.values():
        rng.shuffle(bucket)

    dropped: dict[str, int] = {}
    # Apply caps one at a time; each cap is relative to the rest of the set, so
    # the uncapped remainder is what the share is computed against.
    for category, cap in caps.items():
        if category not in buckets or cap >= 1.0:
            continue
        others = sum(len(v) for k, v in buckets.items() if k is not category)
        if not others:
            continue
        allowed = int(others * cap / (1.0 - cap))
        if len(buckets[category]) > allowed:
            dropped[category.value] = len(buckets[category]) - allowed
            buckets[category] = buckets[category][:allowed]

    merged = [ex for bucket in buckets.values() for ex in bucket]
    rng.shuffle(merged)
    return merged, dropped


def summarise(examples: list[ToolCallExample]) -> str:
    counts: collections.Counter[str] = collections.Counter(e.category.value for e in examples)
    sources: collections.Counter[str] = collections.Counter(e.source for e in examples)
    total = len(examples) or 1
    lines = []
    for category in Category:
        if counts[category.value]:
            n = counts[category.value]
            lines.append(f"  {category.value:<14} {n:>6}  ({n / total:.1%})")
    lines.append("  " + "  ".join(f"{k}={v}" for k, v in sorted(sources.items())))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--glaive", default="data/raw/glaive/glaive-function-calling-v2.json")
    parser.add_argument("--xlam", default="data/raw/xlam/xlam_function_calling_60k.json")
    parser.add_argument("--eval", default="data/eval/bfcl.jsonl")
    parser.add_argument("--out", default="data/train/mix.jsonl")
    parser.add_argument("--val-out", default="data/train/mix_val.jsonl")
    parser.add_argument("--val-frac", type=float, default=0.02)
    parser.add_argument("--max-abstention", type=float, default=0.30)
    parser.add_argument(
        "--hard-negative-frac",
        type=float,
        default=0.5,
        help="Share of the abstention budget replaced by synthesised hard negatives. "
        "The first fine-tune failed on difficulty, not quantity, of abstention data.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=20000,
        help="Cap total training examples. The full merged set is ~130k, which is "
        "many hours per epoch on a 6 GB card; dataset size is its own ablation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    examples: list[ToolCallExample] = []
    for name, path, loader in (
        ("glaive", args.glaive, glaive.load_examples),
        ("xlam", args.xlam, xlam.load_examples),
    ):
        if not Path(path).exists():
            print(f"skipping {name}: {path} not found")
            continue
        loaded = list(loader(path))
        print(f"{name}: {len(loaded)} usable examples")
        examples.extend(loaded)

    if not examples:
        raise SystemExit("no training sources found")

    print(f"\nmerged: {len(examples)}")
    print(summarise(examples))

    evaluation = list(read_jsonl(args.eval))
    report = check(examples, evaluation)
    print(f"\n{report.format()}")
    if not report.clean:
        examples, removed = filter_leaked(examples, evaluation)
        print(f"  removed {removed} leaked training examples")

    caps = {**DEFAULT_CAPS, Category.IRRELEVANCE: args.max_abstention}
    examples, dropped = cap_categories(examples, caps, args.seed)
    if dropped:
        print(f"\nrebalanced: dropped {dropped}")

    if args.hard_negative_frac > 0:
        callable_examples = [e for e in examples if not e.is_abstention]
        easy = [e for e in examples if e.is_abstention]

        # Replace a share of the easy abstentions rather than adding on top, so
        # the overall abstention budget stays where the cap put it.
        n_hard = int(len(easy) * args.hard_negative_frac)
        donors = donor_tools(callable_examples)
        hard = generate(callable_examples, n_hard, donors, seed=args.seed)

        kept_easy = easy[: len(easy) - len(hard)]
        examples = callable_examples + kept_easy + hard
        random.Random(args.seed).shuffle(examples)

        print(
            f"\nhard negatives: {len(hard)} synthesised (replacing easy abstentions); "
            f"abstention mix now {len(kept_easy)} easy / {len(hard)} hard"
        )
        # A source example and its negative both remain in the set on purpose:
        # same query, different tools, different correct answer. That contrast is
        # what teaches the model to read the tool list rather than the query alone.

    if args.limit and len(examples) > args.limit:
        # Stratified: take the same proportion from each category rather than a
        # head slice, which would skew toward whichever source loaded first.
        by_category: dict[Category, list[ToolCallExample]] = collections.defaultdict(list)
        for example in examples:
            by_category[example.category].append(example)
        keep: list[ToolCallExample] = []
        fraction = args.limit / len(examples)
        for bucket in by_category.values():
            keep.extend(bucket[: max(1, int(len(bucket) * fraction))])
        random.Random(args.seed).shuffle(keep)
        print(f"\nsubsampled {len(examples)} -> {len(keep)} (stratified)")
        examples = keep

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
