---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
license: apache-2.0
tags:
  - function-calling
  - tool-use
  - qlora
  - peft
datasets:
  - glaiveai/glaive-function-calling-v2
  - Salesforce/xlam-function-calling-60k
language:
  - en
---

# toolcall-qwen2.5-1.5b

A QLoRA adapter fine-tuning **Qwen2.5-1.5B-Instruct** to emit structured tool
calls, and — equally — to decline when no available tool can answer.

Trained on a single 6 GB consumer laptop GPU (RTX 4050 Laptop) in 138 minutes.

| | |
|---|---|
| Base model | Qwen/Qwen2.5-1.5B-Instruct |
| Method | QLoRA, 4-bit NF4, rank 16, attention projections only |
| Trainable parameters | 4,358,144 (0.5% of the model) |
| Adapter size | ~17 MB |
| Training data | 19,600 examples from Glaive + xLAM + synthesised hard negatives |
| Evaluation | Berkeley Function Calling Leaderboard (BFCL v3), AST matching |

## What it does

Given a user request and a set of tool definitions, it returns a JSON array of
calls — or a short refusal when none of the tools apply. It is trained for
single-turn decisions: *which tool, with which arguments, or none*.

## Results

300 stratified BFCL examples, seed 42, identical set across every row. AST
matching — the generated call is compared structurally to the reference; nothing
is executed.

| Model | Overall | Callable | Abstain | Malformed | p50 latency |
|---|---|---|---|---|---|
| Qwen2.5-1.5B base, zero-shot | 64.7% | 59.2% | 75.8% | 5.0% | 3.59s |
| Qwen2.5-1.5B base, few-shot (4) | 64.3% | 61.2% | 70.7% | 1.7% | 3.58s |
| **This adapter** | **69.3%** | 66.7% | 74.7% | 1.0% | 2.52s |
| Claude Haiku 4.5 (API) | 80.7% | 78.6% | 84.8% | 0.0% | 1.32s |
| Claude Opus 5 (API) | 80.3% | 79.1% | 82.8% | 0.0% | 3.10s |

*Callable* excludes the abstention split. *Malformed* is output that attempted a
call but could not be parsed.

Against the base model: **+4.6 points overall**, malformed output cut from 5.0%
to 1.0%, and 30% lower median latency.

## Intended use

- Tool/function selection and argument construction in an agent loop
- On-device or on-premise deployment where request data must not leave the machine
- Cost-sensitive routing where a frontier API is disproportionate

## Out of scope

- **Multi-turn tool use.** Trained only on single-turn decisions. Interpreting a
  tool *result* and deciding what to do next is a different task and is untested.
- **Languages other than English.** Both training corpora are English.
- **Safety-critical decisions.** It calls a tool when it should abstain roughly
  25% of the time. Any consequential action must be gated by something other
  than this model.
- **Executing the calls it produces.** Argument values are frequently wrong even
  when the tool choice is right. Validate against the tool schema before acting.

## Limitations

**It is ~11 points behind a frontier API.** 69.3% against Haiku 4.5's 80.7%. The
case for this model is cost and locality, not accuracy parity.

**Abstention is its weakest behaviour, and is worse than the base model's.**
74.7% against 75.8% untrained. Fine-tuning for tool calling degrades declining;
this adapter recovers most of that loss but not all of it (see Failure modes).

**Evaluation is on 300 examples, not the full 3,472.** That carries roughly ±5
percentage points. Differences smaller than that between configurations are not
meaningful, including some reported here.

**Argument construction lags tool selection.** Tool-name accuracy is 87.6%
against 69.3% overall — it usually picks the right tool and then fills it in
wrong. This is the dominant remaining error.

**Parallel calls are the weakest category** at 50.0%, notably worse than
configurations that also adapt the MLP projections (57.9%).

## Known failure modes

**Abstention collapse under naive fine-tuning.** An earlier version of this
adapter improved every callable category while driving the false-call rate from
24% to 82% — it had effectively lost the ability to say no. Overall accuracy fell
14 points, and the aggregate metric alone did not reveal why.

The cause was the *difficulty* of the abstention training data rather than its
quantity. The mix was already 30% abstention, but those examples were
near-trivial ("book me a flight" when only a currency converter is offered),
while the benchmark tests near-misses — tools that look applicable and cannot do
the specific thing asked.

The fix was synthesising hard negatives: take a request the model *can* satisfy,
remove the tool that satisfies it, keep the topical distractors. Abstention
recovered from 18.2% to 71.7% with the mix otherwise unchanged.

**Eagerness is the residual risk.** Even fixed, this model calls a tool on ~25%
of requests it should decline. Deploy it with an independent check on
consequential actions.

## Training data

19,600 examples, merged from two public corpora because neither is sufficient
alone — Glaive contains **no** parallel-call examples, xLAM contains **no**
abstentions.

| Source | Contribution | Licence |
|---|---|---|
| [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | abstentions, single calls | Apache 2.0 |
| [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | parallel calls, multi-tool selection | **CC-BY-4.0 — attribution required** |
| Synthesised hard negatives | ~2,860 abstention examples derived from the above | inherits source licences |

Final mix: 25.5% single-tool, 22.4% multi-tool, 22.8% parallel, 29.3% abstention.

**Decontamination.** Training data was checked against the evaluation set on
normalised query text and call signatures. Three BFCL queries appeared verbatim
in xLAM and were removed. Shared call signatures for generic utilities
(`calculate_bmi`, `calculate_distance`) remain and are expected — they occur
independently in corpora built separately.

## Training procedure

| | |
|---|---|
| Method | QLoRA (4-bit NF4, double quantisation, bf16 compute) |
| Rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj` |
| Learning rate | 2e-4, cosine schedule, 3% warmup |
| Effective batch | 16 (batch 4 × accumulation 4) |
| Epochs | 1 |
| Max sequence length | 1024 (1.6% of examples dropped, not truncated) |
| Optimiser | paged AdamW 8-bit |
| Hardware | 1× RTX 4050 Laptop, 6 GB |
| Peak VRAM | ~3.4 GB |
| Training time | 138 minutes |

**Loss is computed on the completion only.** Prompts are dominated by serialised
tool schemas, often several times longer than the answer; training on the full
sequence would spend most of the gradient teaching the model to reproduce
schemas it is *given* at inference.

**Over-length examples are dropped, not truncated.** Truncation would cut into
the target and teach the model to emit half-finished calls — the exact failure
being trained away.

## Evaluation methodology

Scored by AST matching in the style of BFCL: function name, argument names and
argument values compared structurally, without execution. Types are strict —
`"5"` does not satisfy an integer parameter, because real APIs reject it.

Metrics deliberately separate failure modes that a single accuracy figure hides:
malformed-output rate (predicts agent-loop breakage), false-call rate (eagerness
on unanswerable requests), and tool-name accuracy (separates *selection* from
*argument construction*).

Failed requests — API errors, CUDA OOM — are counted separately and excluded
from every rate. An infrastructure failure scored as a wrong answer produces a
number that is quietly wrong.

## How to use

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen2.5-1.5B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
model = PeftModel.from_pretrained(model, "toolcall-qwen2.5-1.5b")

messages = [{"role": "user", "content": "What's the weather in Paris?"}]
tools = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get current weather for a city.",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string"}},
                   "required": ["city"]},
}}]

prompt = tokenizer.apply_chat_template(
    messages, tools=tools, add_generation_prompt=True, tokenize=False
)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
print(tokenizer.decode(model.generate(**inputs, max_new_tokens=512, do_sample=False)[0]))
```

Merging the adapter (`merge_and_unload`) makes inference ~2.5× faster at a cost
of roughly 1.7 accuracy points, because merged weights are re-quantised to 4-bit
at load and the adapter's precision is rounded away. Both configurations are
legitimate; the trade-off is measured, not assumed.

## Attribution

Trained on data from [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
(CC-BY-4.0) and [glaiveai/glaive-function-calling-v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2)
(Apache 2.0). Evaluated on the [Berkeley Function Calling Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard)
(Apache 2.0). Base model [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
(Apache 2.0).

The adapter is released under Apache 2.0. Downstream users inherit the CC-BY-4.0
attribution requirement from the xLAM training data.

## Reproducing

Code, evaluation harness and the full experiment history:
[github.com/Premar19/small-model-tool-calling](https://github.com/Premar19/small-model-tool-calling)

Every model version, its configuration, metrics and lineage is recorded in an
MLflow model registry (`scripts/register_models.py`); training telemetry is in
Weights & Biases.
