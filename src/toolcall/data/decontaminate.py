"""Checking that training data has not leaked into the evaluation set.

If a BFCL test item appears in training, every number in the writeup is worth
nothing — and it is the first thing a careful reader probes. So this runs as a
mandatory build step rather than a thing to remember, and it reports what it
found even when the answer is zero.

Two independent signals, because either alone misses real leakage:

`query overlap`
    The user's request, normalised (lowercased, punctuation stripped, whitespace
    collapsed). Catches a test question reproduced verbatim in training.

`signature overlap`
    The tool name plus its sorted argument names. Catches the subtler case where
    the phrasing differs but the model has already been trained on the exact
    call it is about to be tested on.

Signature overlap is expected to be non-zero and is *not* automatically
disqualifying — public tool corpora share obvious functions like `get_weather`.
It is reported so the decision is made deliberately rather than by default.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable

from toolcall.data.schemas import ToolCallExample

_PUNCT = re.compile(r"[^\w\s]")
_SPACE = re.compile(r"\s+")


def normalise_query(text: str) -> str:
    """Aggressive normalisation — deliberately over-matches rather than under."""
    text = unicodedata.normalize("NFKC", text or "").casefold()
    text = _PUNCT.sub(" ", text)
    return _SPACE.sub(" ", text).strip()


def call_signatures(example: ToolCallExample) -> set[str]:
    """``name(arg1,arg2)`` for each expected call, arguments sorted."""
    signatures = set()
    for gold in example.expected:
        args = ",".join(sorted(gold.arguments))
        signatures.add(f"{gold.name}({args})")
    return signatures


@dataclass
class Report:
    n_train: int = 0
    n_eval: int = 0
    query_overlap: list[str] = field(default_factory=list)
    signature_overlap: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """Query overlap is the disqualifying signal; signature overlap is context."""
        return not self.query_overlap

    def format(self) -> str:
        lines = [
            f"decontamination: {self.n_train} train vs {self.n_eval} eval",
            f"  exact query overlap      {len(self.query_overlap)}",
            f"  shared call signatures   {len(self.signature_overlap)}",
        ]
        for query in self.query_overlap[:10]:
            lines.append(f"    LEAK: {query[:100]}")
        if self.signature_overlap:
            shown = ", ".join(sorted(self.signature_overlap)[:5])
            lines.append(f"    shared signatures (expected, not disqualifying): {shown}")
        return "\n".join(lines)


def check(train: Iterable[ToolCallExample], evaluation: Iterable[ToolCallExample]) -> Report:
    """Compare a training set against an evaluation set."""
    eval_examples = list(evaluation)
    eval_queries = {normalise_query(e.user_query) for e in eval_examples}
    eval_queries.discard("")
    eval_signatures: set[str] = set()
    for example in eval_examples:
        eval_signatures |= call_signatures(example)

    report = Report(n_eval=len(eval_examples))
    seen_queries: set[str] = set()
    seen_signatures: set[str] = set()

    for example in train:
        report.n_train += 1
        query = normalise_query(example.user_query)
        if query and query in eval_queries and query not in seen_queries:
            seen_queries.add(query)
            report.query_overlap.append(query)
        for signature in call_signatures(example) & eval_signatures:
            if signature not in seen_signatures:
                seen_signatures.add(signature)
                report.signature_overlap.append(signature)

    return report


def filter_leaked(
    train: Iterable[ToolCallExample], evaluation: Iterable[ToolCallExample]
) -> tuple[list[ToolCallExample], int]:
    """Drop training examples whose query appears in the evaluation set."""
    eval_queries = {normalise_query(e.user_query) for e in evaluation}
    eval_queries.discard("")

    kept: list[ToolCallExample] = []
    removed = 0
    for example in train:
        if normalise_query(example.user_query) in eval_queries:
            removed += 1
        else:
            kept.append(example)
    return kept, removed
