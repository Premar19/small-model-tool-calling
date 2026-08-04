"""Local HuggingFace generator — base models and QLoRA adapters.

Sized for 6 GB of VRAM: 4-bit NF4 quantisation by default, greedy decoding, one
example at a time. Batching would be faster but makes per-example latency
meaningless, and latency is one of the numbers this project reports.

Prompt format follows the model's own chat template when that template supports
tools (Qwen2.5 and Llama 3.x do). Evaluating a tool-capable model through a
hand-rolled prompt would understate it, and the fine-tune is trained on the same
path it is evaluated on, so training and inference never disagree on format.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from toolcall.data.schemas import ToolCallExample
from toolcall.models.base import Generation
from toolcall.prompts import build_messages

DEFAULT_MAX_NEW_TOKENS = 512


def quantization_config() -> BitsAndBytesConfig:
    """4-bit NF4 with double quantisation — the QLoRA recipe."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


class HFGenerator:
    """Wraps a local causal LM, optionally with a PEFT adapter attached."""

    def __init__(
        self,
        model_id: str,
        adapter_path: str | None = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        name: str | None = None,
        exemplars: Sequence[ToolCallExample] = (),
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.max_new_tokens = max_new_tokens
        # Fixed across the whole run: varying exemplars per example would make
        # the comparison against other configurations meaningless.
        self.exemplars = list(exemplars)
        self.name = name or (f"{model_id}+{adapter_path}" if adapter_path else model_id)

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quantization_config() if load_in_4bit else None,
            dtype=torch.bfloat16,
            device_map="auto",
        )

        if adapter_path:
            from peft import PeftModel  # imported lazily so base-model runs skip it

            self.model = PeftModel.from_pretrained(self.model, adapter_path)

        self.model.eval()
        self.supports_tool_template = self._probe_tool_template()

    def _probe_tool_template(self) -> bool:
        """Does this tokenizer's chat template accept a `tools` argument?

        Probed once at load rather than guessed from the model name, because the
        answer belongs to the template, not the checkpoint.
        """
        try:
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": "hi"}],
                tools=[{"type": "function", "function": {"name": "f", "description": "", "parameters": {}}}],
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception:
            return False
        return True

    def build_prompt(self, example: ToolCallExample) -> str:
        if self.supports_tool_template:
            return self.tokenizer.apply_chat_template(
                build_messages(example, style="chat_template", exemplars=self.exemplars),
                tools=[t.to_openai() for t in example.tools],
                add_generation_prompt=True,
                tokenize=False,
            )
        return self.tokenizer.apply_chat_template(
            build_messages(example, style="explicit", exemplars=self.exemplars),
            add_generation_prompt=True,
            tokenize=False,
        )

    @torch.inference_mode()
    def generate(self, example: ToolCallExample) -> Generation:
        prompt = self.build_prompt(example)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        started = time.perf_counter()
        try:
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # greedy — results must be reproducible
                pad_token_id=self.tokenizer.pad_token_id,
            )
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            return Generation(latency_s=time.perf_counter() - started, error=f"OOM: {exc}")
        latency = time.perf_counter() - started

        generated = output[0][inputs["input_ids"].shape[-1] :]
        text = self.tokenizer.decode(generated, skip_special_tokens=False)

        return Generation(
            text=text,
            calls=None,  # free text — the harness parses it
            latency_s=latency,
            output_tokens=int(generated.shape[-1]),
            meta={"prompt_tokens": int(inputs["input_ids"].shape[-1])},
        )

    def peak_memory_mib(self) -> float:
        """Peak VRAM since the last reset — reported alongside accuracy."""
        return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else 0.0
