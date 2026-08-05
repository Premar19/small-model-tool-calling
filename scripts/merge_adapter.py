"""Merge a QLoRA adapter into its base model.

    python scripts/merge_adapter.py --adapter checkpoints/qwen1.5b-r16-hn \
        --out checkpoints/qwen1.5b-r16-hn-merged

An unmerged adapter runs the LoRA matrices as extra matmuls at every targeted
layer on every forward pass, which roughly doubled evaluation time in practice.
Merging folds them into the base weights, so the result is an ordinary model:
faster, and representative of how the fine-tune would actually be deployed.

The merge happens in bf16, not 4-bit. Folding low-rank updates into quantised
weights would round them through the 4-bit grid and lose most of what was
learned, so the base is reloaded unquantised for this step. A 1.5B model in
bf16 is roughly 3 GB, which fits.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
from peft import PeftConfig, PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--base", help="Base model id; read from the adapter config when omitted")
    args = parser.parse_args()

    base_id = args.base or PeftConfig.from_pretrained(args.adapter).base_model_name_or_path
    print(f"base:    {base_id}")
    print(f"adapter: {args.adapter}")

    model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="cpu")
    model = PeftModel.from_pretrained(model, args.adapter)
    model = model.merge_and_unload()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)

    tokenizer = AutoTokenizer.from_pretrained(args.adapter if (Path(args.adapter) / "tokenizer.json").exists() else base_id)
    tokenizer.save_pretrained(out)

    size_mb = sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20
    print(f"\nmerged model written to {out} ({size_mb:.0f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
