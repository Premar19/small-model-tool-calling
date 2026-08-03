# Small-model tool calling

**How cheap can an agent's model get before it stops working?**

Fine-tuning a 1.5B/3B model to emit reliable structured tool calls on 6 GB of
consumer VRAM, then asking the question the benchmark leaderboards don't: does a
benchmark improvement actually make the *agent* more reliable?

> **Status: evaluation harness built and tested. No results yet.** Every number
> in this README is a placeholder until the runs are done. Nothing here is
> claimed as measured.

## Why this exists

A lot of agent cost is routing and tool selection — deciding which function to
call and with what arguments. That work is paid for at frontier-model rates
because small models are unreliable at it. This project measures how unreliable,
fixes it with QLoRA, and then checks whether the fix survives contact with a real
agent loop.

The interesting result is not the benchmark delta. It is the gap between the
benchmark delta and the downstream one.

## Results

Not yet measured. The table below is the shape the results will take.

| Model | AST accuracy (strict) | Malformed rate | False-call rate | p95 latency | $/1k calls |
|---|---|---|---|---|---|
| Qwen2.5-1.5B — zero-shot | — | — | — | — | — |
| Qwen2.5-1.5B — few-shot | — | — | — | — | — |
| Qwen2.5-1.5B — QLoRA *(ours)* | — | — | — | — | — |
| Qwen2.5-3B — QLoRA *(ours)* | — | — | — | — | — |
| Frontier API — native tool use | — | — | — | — | — |

## What gets measured, and why

A single accuracy figure hides the failure modes that matter when a model drives
an agent, so the harness reports four numbers rather than one:

- **AST accuracy (strict)** — right function, right arguments, right *types*.
  `"5"` does not satisfy an integer parameter, because real APIs reject it.
  Lenient accuracy is reported alongside it, which separates "wrong value" from
  "right value, wrong JSON type" — different failures, different fixes.
- **Malformed rate** — output that clearly attempted a call but could not be
  parsed. This is what predicts agent-loop breakage, and it is usually what
  fine-tuning fixes first.
- **False-call rate** — calls made on the irrelevance split, where abstaining was
  correct. Small models are eager; offering a tool is often enough to make them
  use it.
- **Name accuracy** — right function, arguments possibly wrong. The gap between
  this and strict accuracy separates tool *selection* from argument
  *construction*.

Failed requests — API errors, CUDA OOM — are counted separately and excluded
from every rate. An infrastructure failure scored as a wrong answer is the
fastest way to publish a number that is quietly wrong.

## Layout

```
src/toolcall/
  data/schemas.py     normalised example format; every source dataset maps into it
  prompts.py          chat-template and explicit prompt paths
  eval/parser.py      recovers tool calls from the four formats models actually emit
  eval/ast_match.py   BFCL-style argument matching, strict and lenient
  eval/metrics.py     per-example records and the aggregate table
  eval/harness.py     run a generator over a dataset, score the results
  models/hf_local.py  local base models and QLoRA adapters (4-bit NF4)
  models/api.py       frontier baseline, native tool use
scripts/run_eval.py   CLI
tests/                64 tests, mostly on the parser and the matcher
```

## Setup

```bash
python -m venv .venv && ./.venv/Scripts/python.exe -m pip install -r requirements.txt
```

Run the tests:

```bash
./.venv/Scripts/python.exe -m pytest
```

Check a dataset loads without running a model:

```bash
./.venv/Scripts/python.exe scripts/run_eval.py --data data/fixtures/smoke.jsonl --model local --dry-run
```

Evaluate a local model:

```bash
./.venv/Scripts/python.exe scripts/run_eval.py --data data/fixtures/smoke.jsonl --model local --model-id Qwen/Qwen2.5-1.5B-Instruct
```

## Hardware

Everything except the 7B comparison runs on an RTX 4050 Laptop GPU (6 GB, ~5 GB
usable). Training is Windows-native; the vLLM multi-adapter serving benchmark
needs WSL2 or Colab, since vLLM has no native Windows support.

## Notes on the evaluation

**The parser accepts four formats.** Qwen-style `<tool_call>` tags, fenced JSON,
bare JSON buried in prose, and Python-style `[fn(a=1)]`. A harness that
understands only one of them scores format drift as a wrong answer, which
inflates the apparent gain from fine-tuning — the fine-tune mostly fixes format.

**Abstention and malformed output are different.** Producing no call is correct
on the irrelevance split; producing a mangled call never is. Conflating them
makes an eager-but-broken model look well behaved.

**Native tool use is not run through the parser.** A model with structured tool
output gets scored on its structured output. Forcing the API baseline to play the
JSON-in-a-text-box game the small models play would flatter the fine-tune.
