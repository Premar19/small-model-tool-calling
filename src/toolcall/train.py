"""QLoRA fine-tuning for tool calling, sized for 6 GB of VRAM.

The defaults here are not generic LoRA defaults — they are what fits on an RTX
4050 Laptop (6141 MiB total, ~5 GB usable once the desktop has its share):

- 4-bit NF4 with double quantisation, bf16 compute
- batch size 1 with gradient accumulation, so the effective batch is decoupled
  from what the card can hold
- gradient checkpointing, trading recompute for activation memory
- paged 8-bit AdamW, so an optimiser-state spike pages to host RAM instead of
  hard-OOMing mid-epoch

Two choices are about the task rather than the hardware:

**Loss is computed on the completion only.** Tool-calling prompts are dominated
by serialised tool schemas — often several times longer than the answer. Training
on the full sequence spends most of the gradient signal teaching the model to
reproduce schemas it is *given* at inference, which is not the task.

**Targets are rendered by the same code that renders evaluation prompts.** If
training and evaluation disagree about the output format, the fine-tune learns a
format the harness then scores as malformed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolcall.data.schemas import ToolCallExample, read_jsonl
from toolcall.models.hf_local import quantization_config
from toolcall.prompts import build_messages, render_target

# Attention *and* MLP projections. Attention-only is the common default and is
# cheaper, but which one wins here is an ablation the project runs rather than
# an assumption it makes.
DEFAULT_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

# Attention projections only — the cheaper, more common default. Whether the
# MLP projections earn their extra parameters is measured, not assumed.
ATTENTION_ONLY_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass
class TrainConfig:
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    output_dir: str = "checkpoints/run"

    # LoRA
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = DEFAULT_TARGET_MODULES

    # Optimisation
    learning_rate: float = 2e-4
    epochs: float = 2.0
    batch_size: int = 1
    grad_accum: int = 16  # effective batch 16
    warmup_ratio: float = 0.03
    lr_scheduler: str = "cosine"
    max_grad_norm: float = 0.3
    seed: int = 42

    # Memory
    max_seq_length: int = 2048
    load_in_4bit: bool = True
    gradient_checkpointing: bool = True

    # Bookkeeping
    logging_steps: int = 10
    save_steps: int = 200
    eval_steps: int = 200
    report_to: str = "none"  # "wandb" once a project is configured
    run_name: str | None = None

    def lora_config(self) -> LoraConfig:
        return LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha,
            lora_dropout=self.dropout,
            target_modules=list(self.target_modules),
            bias="none",
            task_type="CAUSAL_LM",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.__dict__,
            "target_modules": list(self.target_modules),
            "effective_batch_size": self.batch_size * self.grad_accum,
        }


def load_tokenizer(config: TrainConfig) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(config.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Causal LM with variable-length prompts: pad on the right so the completion
    # boundary the collator masks against stays where the tokenizer put it.
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(config: TrainConfig) -> Any:
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id,
        quantization_config=quantization_config() if config.load_in_4bit else None,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False  # incompatible with gradient checkpointing
    if config.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=config.gradient_checkpointing
        )
    return model


def format_example(example: ToolCallExample, tokenizer: Any, supports_tools: bool) -> dict[str, str]:
    """Render one example into a prompt/completion pair.

    Returned as two fields rather than one concatenated string so the trainer can
    mask the prompt out of the loss.
    """
    if supports_tools:
        prompt = tokenizer.apply_chat_template(
            build_messages(example, style="chat_template"),
            tools=[t.to_openai() for t in example.tools],
            add_generation_prompt=True,
            tokenize=False,
        )
    else:
        prompt = tokenizer.apply_chat_template(
            build_messages(example, style="explicit"),
            add_generation_prompt=True,
            tokenize=False,
        )

    return {"prompt": prompt, "completion": render_target(example.expected) + tokenizer.eos_token}


def build_dataset(path: str | Path, tokenizer: Any, supports_tools: bool):
    from datasets import Dataset

    rows = [format_example(ex, tokenizer, supports_tools) for ex in read_jsonl(path)]
    return Dataset.from_list(rows)


def supports_tool_template(tokenizer: Any) -> bool:
    """Whether this tokenizer's chat template accepts a `tools` argument."""
    try:
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}],
            add_generation_prompt=True,
            tokenize=False,
        )
    except Exception:
        return False
    return True
