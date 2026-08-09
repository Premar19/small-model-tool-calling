# Small-model tool calling

**How cheap can an agent's model get before it stops working?**

Fine-tuning a 1.5B/3B model to emit reliable structured tool calls on 6 GB of
consumer VRAM, then asking the question the benchmark leaderboards don't: does a
benchmark improvement actually make the *agent* more reliable?

> **Status: first full experimental cycle complete.** All numbers below are
> measured on 300 stratified BFCL examples (seed 42), identical across every
> row. Ablations, the full 3,472-example run, and the serving benchmark are
> still outstanding.

## Why this exists

A lot of agent cost is routing and tool selection — deciding which function to
call and with what arguments. That work is paid for at frontier-model rates
because small models are unreliable at it. This project measures how unreliable,
fixes it with QLoRA, and then checks whether the fix survives contact with a real
agent loop.

The interesting result is not the benchmark delta. It is the gap between the
benchmark delta and the downstream one.

## Results

300 stratified BFCL examples, seed 42, identical set for every row.

| Model | Overall | Callable | Abstain | Malformed | p50 | $/1k calls |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B zero-shot | 64.7% | 59.2% | 75.8% | 5.0% | 6.6s | — |
| Qwen2.5-1.5B few-shot (3) | 62.7% | 52.2% | 83.8% | 4.3% | 4.3s | — |
| Qwen2.5-1.5B QLoRA v1 | 50.3% | 66.2% | 18.2% | 1.3% | 6.3s | — |
| **Qwen2.5-1.5B QLoRA v2** | **70.7%** | **70.1%** | **71.7%** | **1.0%** | 4.9s | — |
| Claude Haiku 4.5 | 80.7% | 78.6% | 84.8% | 0.0% | 1.3s | $1.72 |
| Claude Opus 5 | 80.3% | 79.1% | 82.8% | 0.0% | 3.1s | $8.75 |

*Callable* excludes the irrelevance split. Local latencies are provisional —
early runs were measured with other GPU load present and need re-taking.

### Three findings

**Fine-tuning improved capability and destroyed a safety behaviour, and the
aggregate metric hid it.** v1 raised callable accuracy 59.2% → 66.2% and cut
malformed output from 5.0% to 1.3%, while driving the false-call rate from 24%
to 82%: on 57 of 99 irrelevance examples the base model correctly declined and
the tuned model fired a call. Overall accuracy fell 14 points. The model got
better at the task and worse at the job.

**The cause was the difficulty of the abstention data, not its quantity.** The
mix was already capped at 30% abstention, but 44% came from xLAM, which has no
abstention examples at all, and every abstention came from Glaive, where
refusals are obvious. Replacing half of them with synthesised near-misses —
take a satisfiable request, remove the tool that satisfies it, keep the
distractors — recovered abstention from 18.2% to 71.7% and pushed callable
accuracy higher still, to 70.1%. One variable changed.

**Paying more for a frontier model buys nothing on this task.** Opus 5 costs 5x
Haiku 4.5 and scores no better (80.3% vs 80.7%), winning on `multiple` and
losing on `parallel`.

## LoRA ablation

All four trained on identical data and seed, merged, and evaluated on the same
300 examples.

| Config | Overall | Callable | Abstain | Malformed | Params | Train |
|---|---|---|---|---|---|---|
| rank 8, all modules | 68.0% | 66.7% | 70.7% | 1.0% | 9.2M | 186m |
| rank 16, all modules | 69.0% | 67.7% | 71.7% | 1.3% | 18.5M | 253m |
| rank 64, all modules | 65.3% | 62.2% | 71.7% | 2.7% | 73.9M | 198m |
| **rank 16, attention-only** | **69.3%** | 66.7% | **74.7%** | 1.0% | **4.4M** | **138m** |

**Capacity did not help.** Rank 64 is worst on overall accuracy, callable
accuracy and malformed rate despite 8x the parameters of rank 8, with a higher
training loss to match (0.0362 vs 0.0322).

**The smallest config matches the best.** Attention-only reaches 69.3% on 4.4M
trainable parameters — 4.2x fewer than rank 16 all-modules, 17x fewer than rank
64 — training in 138 minutes rather than 253.

**The top three are statistically indistinguishable.** 68.0 / 69.0 / 69.3 at
n=300 sit inside a roughly +/-5 point interval. The supportable claim is that
performance is flat from rank 8 through rank 16 and attention-only loses
nothing, not that attention-only wins. Confirming any ordering needs the full
3,472-example set.

**Rank is not a speed knob.** Rank 8 (186m) and rank 64 (198m) differ by 6%
despite 8x the trainable parameters: cost is dominated by the frozen base model,
not the adapter. Target modules do matter — attention-only is 45% faster than
all-modules at the same rank.

**One real trade-off.** Attention-only has the best abstention (74.7%, nearest
the base model's 75.8%) and best `multiple` (68.0%), but the worst parallel
calling (50.0% vs 57.9%). The MLP projections earn their place on multi-call
outputs specifically.

## Merged vs unmerged serving

A LoRA adapter can be served unmerged (extra matmuls per targeted layer) or
merged into the base weights. Both configurations were measured for both
configs, so the trade-off is known rather than assumed.

| Config | Unmerged | Merged | Merge penalty |
|---|---|---|---|
| rank 16, all modules | **70.7%** | 69.0% | -1.7 |
| rank 16, attention-only | 69.3% | 69.3% | **0.0** |

Merging re-quantises the combined weights to 4-bit at load, which rounds away
adapter precision. That costs 1.7 points when the MLP projections are adapted
and nothing measurable when only attention is — so attention-only gets the ~2.5x
inference speedup for free, which is why it is the promoted deployment
configuration despite not holding the highest number.

**Best measured result: 70.7%** (rank 16, all modules, unmerged).
**Promoted for deployment: attention-only** (4.4M parameters, no merge penalty).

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

## Lifecycle tracking

Two tools, two jobs:

- **Weights & Biases** — training telemetry: loss curves, eval loss, learning
  rate, compared across the ablation runs.
- **MLflow Model Registry** — a versioned record of every model produced, the
  configuration that produced it, its metrics, and which version is promoted.

```bash
python scripts/register_models.py     # rebuilds the registry from outputs/ and checkpoints/
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Five registered versions, including the two that failed. `qlora-r16-v1` is kept
with `status=superseded` and `defect=abstention-collapse`, and `qlora-r64` with
`status=rejected` — a registry holding only successes cannot show why the next
version exists.

Promotion is by rule rather than by eye (`choose_champion`): highest accuracy
among validated candidates, and where configurations sit within the evaluation's
noise band, the smallest adapter wins. Adapter size is measured exactly; a
1-point accuracy gap at n=300 is not. That currently promotes the attention-only
config — 69.3% on 4.4M trainable parameters.

Nothing in the registry is typed in by hand: every metric is read from the
artefacts the runs wrote, so the registry cannot drift from the results.

[MODEL_CARD.md](MODEL_CARD.md) documents intended use, out-of-scope use,
limitations, known failure modes, data provenance and licence obligations.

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
