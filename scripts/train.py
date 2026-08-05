"""QLoRA fine-tuning for tool calling.

    python scripts/train.py --train data/train/mix.jsonl --out checkpoints/qwen1.5b-r16

Over-length examples are *dropped*, not truncated. TRL truncates by default,
which on this dataset would cut into the completion and teach the model to emit
half-finished calls — the exact failure the fine-tune is meant to remove. At
max_length 1024 that costs about 1.6% of the data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from datasets import Dataset  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from toolcall.data.schemas import read_jsonl  # noqa: E402
from toolcall.train import (  # noqa: E402
    ATTENTION_ONLY_MODULES,
    DEFAULT_TARGET_MODULES,
    TrainConfig,
    format_example,
    load_model,
    load_tokenizer,
    supports_tool_template,
)


def build_dataset(path: str, tokenizer, supports_tools: bool, max_length: int) -> tuple[Dataset, int]:
    """Render examples and drop any that exceed `max_length` once tokenised."""
    rows, dropped = [], 0
    for example in read_jsonl(path):
        row = format_example(example, tokenizer, supports_tools)
        n_tokens = len(tokenizer(row["prompt"] + row["completion"])["input_ids"])
        if n_tokens > max_length:
            dropped += 1
            continue
        rows.append(row)
    return Dataset.from_list(rows), dropped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="data/train/mix.jsonl")
    parser.add_argument("--val", default="data/train/mix_val.jsonl")
    parser.add_argument("--model-id", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--out", default="checkpoints/qwen1.5b-r16")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=2, help="Per-device batch; raise while VRAM allows")
    parser.add_argument("--grad-accum", type=int, default=8, help="batch-size * grad-accum is the effective batch")
    parser.add_argument("--attn-only", action="store_true", help="Target attention projections only, excluding MLP")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report-to", default="none", help='"wandb" once a project is configured')
    args = parser.parse_args()

    config = TrainConfig(
        model_id=args.model_id,
        output_dir=args.out,
        rank=args.rank,
        alpha=args.alpha,
        learning_rate=args.lr,
        epochs=args.epochs,
        max_seq_length=args.max_length,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seed=args.seed,
        report_to=args.report_to,
        target_modules=ATTENTION_ONLY_MODULES if args.attn_only else DEFAULT_TARGET_MODULES,
    )

    print(f"target modules: {', '.join(config.target_modules)}")

    tokenizer = load_tokenizer(config)
    supports_tools = supports_tool_template(tokenizer)
    print(f"chat template supports tools: {supports_tools}")

    train_ds, dropped_train = build_dataset(args.train, tokenizer, supports_tools, args.max_length)
    val_ds, dropped_val = build_dataset(args.val, tokenizer, supports_tools, args.max_length)
    print(f"train: {len(train_ds)} examples ({dropped_train} dropped as over-length)")
    print(f"val:   {len(val_ds)} examples ({dropped_val} dropped)")

    model = load_model(config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"base loaded | peak VRAM so far: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")

    sft_config = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type=config.lr_scheduler,
        warmup_ratio=config.warmup_ratio,
        max_grad_norm=config.max_grad_norm,
        max_length=args.max_length,  # TRL 1.x renamed this from max_seq_length
        completion_only_loss=True,  # loss on the answer, not the tool schemas
        packing=False,
        # Token lengths span 283 (p50) to 801 (p95); batching similar lengths
        # together keeps padding from dominating the compute at batch > 1.
        group_by_length=True,
        bf16=True,
        optim="paged_adamw_8bit",  # pages to host RAM instead of OOMing
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=config.logging_steps,
        save_strategy="epoch",
        eval_strategy="steps",
        eval_steps=config.eval_steps,
        per_device_eval_batch_size=1,
        report_to=args.report_to,
        run_name=Path(args.out).name,
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=config.lora_config(),
    )

    trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in trainer.model.parameters())
    print(f"trainable params: {trainable:,} of {total:,} ({trainable / total:.2%})")

    started = time.perf_counter()
    result = trainer.train()
    elapsed = time.perf_counter() - started

    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)

    peak = torch.cuda.max_memory_allocated() / 2**20
    meta = {
        "config": config.to_dict(),
        "train_examples": len(train_ds),
        "dropped_over_length": dropped_train,
        "train_runtime_s": round(elapsed, 1),
        "peak_vram_mib": round(peak, 1),
        "final_loss": result.training_loss,
        "trainable_params": trainable,
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"\ndone in {elapsed / 60:.1f} min | final loss {result.training_loss:.4f} | peak VRAM {peak:.0f} MiB")
    print(f"adapter saved to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
