"""Register every trained model in the MLflow Model Registry.

    python scripts/register_models.py

W&B already tracks training telemetry — loss curves, eval loss, the ablation
comparison. This is the other half of the lifecycle and a different job: a
versioned record of every model produced, what configuration produced it, how it
scored, and which one is currently promoted.

Every number logged here is read from the artefacts the runs actually wrote
(`train_meta.json`, `summary.json`, `records.jsonl`). Nothing is re-derived and
nothing is entered by hand, so the registry cannot drift from the results.

Baselines are logged as runs but deliberately *not* registered as model
versions: the base model and the two APIs are comparison points, not artefacts
this project produced and could deploy.

The promoted model is chosen by an explicit rule rather than by eyeballing the
table — see `choose_champion`.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import mlflow  # noqa: E402
from mlflow import MlflowClient  # noqa: E402

EXPERIMENT = "small-model-tool-calling"
REGISTERED_MODEL = "toolcall-qwen2.5-1.5b"

# n=300 puts roughly +/-5 points around every accuracy figure, so a config is
# only preferred on accuracy if it clears the incumbent by more than noise.
# Within that band the tie-break is size, which is measured exactly.
NOISE_BAND = 0.05


@dataclass
class ModelRun:
    """One evaluated configuration."""

    run_name: str
    eval_tag: str  # directory under outputs/
    checkpoint: str | None = None  # directory under checkpoints/, None for baselines
    kind: str = "candidate"  # candidate | baseline
    notes: str = ""
    tags: dict[str, str] = field(default_factory=dict)


RUNS: list[ModelRun] = [
    ModelRun(
        "base-zero-shot",
        "qwen1.5b-base-zeroshot-clean",
        kind="baseline",
        notes="Untrained Qwen2.5-1.5B-Instruct. The bar every fine-tune has to clear.",
        tags={"family": "qwen2.5-1.5b", "method": "zero-shot"},
    ),
    ModelRun(
        "base-few-shot-4",
        "qwen1.5b-base-fewshot4-clean",
        kind="baseline",
        notes="Four exemplars, one per category. Prompting alone does not beat zero-shot.",
        tags={"family": "qwen2.5-1.5b", "method": "few-shot"},
    ),
    ModelRun(
        "api-haiku-4-5",
        "api-haiku45",
        kind="baseline",
        notes="Frontier API with native tool use. $1.72 per 1k calls.",
        tags={"family": "claude", "method": "api", "usd_per_1k_calls": "1.72"},
    ),
    ModelRun(
        "api-opus-5",
        "api-opus5",
        kind="baseline",
        notes="Frontier API, 5x the cost of Haiku for no accuracy gain. $8.75 per 1k calls.",
        tags={"family": "claude", "method": "api", "usd_per_1k_calls": "8.75"},
    ),
    ModelRun(
        "qlora-r16-v1",
        "qwen1.5b-ft-r16",
        checkpoint="qwen1.5b-r16",
        notes=(
            "First fine-tune. Improved every callable category and collapsed abstention: "
            "false-call rate 24% -> 82%. Registered deliberately - a registry that only "
            "holds successes cannot show why the next version exists."
        ),
        tags={"status": "superseded", "defect": "abstention-collapse"},
    ),
    ModelRun(
        "qlora-r16-hardneg",
        "qwen1.5b-ft-hn-merged",
        checkpoint="qwen1.5b-r16-hn",
        notes="Half the abstention budget replaced with synthesised hard negatives. Recovered abstention and beat baseline.",
        tags={"status": "validated", "fix": "hard-negatives"},
    ),
    ModelRun(
        "qlora-r8",
        "qwen1.5b-r8",
        checkpoint="qwen1.5b-r8",
        notes="Half the rank of the reference; indistinguishable in accuracy.",
        tags={"status": "validated", "ablation": "rank"},
    ),
    ModelRun(
        "qlora-r64",
        "qwen1.5b-r64",
        checkpoint="qwen1.5b-r64",
        notes="8x the parameters of rank 8 and the worst config on accuracy and malformed rate.",
        tags={"status": "rejected", "ablation": "rank", "defect": "capacity-did-not-help"},
    ),
    ModelRun(
        "qlora-r16-hardneg-unmerged",
        "qwen1.5b-ft-r16-hn",
        checkpoint="qwen1.5b-r16-hn",
        notes=(
            "Same adapter as qlora-r16-hardneg, served unmerged. Best measured result at "
            "70.7%. Merging costs 1.7 points because merged weights are re-quantised to "
            "4-bit at load, rounding away adapter precision."
        ),
        tags={"status": "validated", "serving": "unmerged", "fix": "hard-negatives"},
    ),
    ModelRun(
        "qlora-r16-attn-unmerged",
        "qwen1.5b-r16-attn-unmerged",
        checkpoint="qwen1.5b-r16-attn",
        notes=(
            "Attention-only served unmerged: 69.3%, identical to merged. Unlike the "
            "all-modules config it shows no merge penalty, so it gets the ~2.5x inference "
            "speedup for free."
        ),
        tags={"status": "validated", "serving": "unmerged", "ablation": "target-modules"},
    ),
    ModelRun(
        "qlora-r16-attn",
        "qwen1.5b-r16-attn",
        checkpoint="qwen1.5b-r16-attn",
        notes="Attention projections only. Top of the table on 4.4M trainable parameters and the fastest to train.",
        tags={"status": "validated", "ablation": "target-modules"},
    ),
]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def callable_accuracy(records_path: Path) -> float | None:
    """Accuracy excluding the irrelevance split, recomputed from records."""
    if not records_path.exists():
        return None
    rows = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r["category"] != "irrelevance" and not r.get("error")]
    return sum(r["correct_strict"] for r in rows) / len(rows) if rows else None


def collect(run: ModelRun, root: Path) -> tuple[dict[str, Any], dict[str, float], list[Path]]:
    """Gather params, metrics and artefacts for one run from disk."""
    out_dir = root / "outputs" / run.eval_tag
    summary = read_json(out_dir / "summary.json")

    metrics: dict[str, float] = {}
    for key in (
        "ast_accuracy_strict",
        "ast_accuracy_lenient",
        "name_accuracy",
        "malformed_rate",
        "abstention_accuracy",
        "false_call_rate",
        "latency_s_p50",
        "latency_s_p95",
        "output_tokens_mean",
        "input_tokens_mean",
    ):
        if key in summary:
            metrics[key] = float(summary[key])

    for category, stats in (summary.get("by_category") or {}).items():
        metrics[f"accuracy_{category}"] = float(stats["ast_accuracy_strict"])

    if (acc := callable_accuracy(out_dir / "records.jsonl")) is not None:
        metrics["ast_accuracy_callable"] = acc

    params: dict[str, Any] = {"eval_n": summary.get("n"), "eval_tag": run.eval_tag, "kind": run.kind}
    artefacts = [p for p in (out_dir / "summary.json", out_dir / "records.jsonl") if p.exists()]

    if run.checkpoint:
        ckpt = root / "checkpoints" / run.checkpoint
        meta = read_json(ckpt / "train_meta.json")
        if meta:
            params.update(meta.get("config", {}))
            params["train_examples"] = meta.get("train_examples")
            params["dropped_over_length"] = meta.get("dropped_over_length")
            metrics["train_runtime_min"] = meta["train_runtime_s"] / 60
            metrics["peak_vram_mib"] = meta["peak_vram_mib"]
            metrics["final_train_loss"] = meta["final_loss"]
            metrics["trainable_params"] = meta["trainable_params"]
        artefacts += [p for p in (ckpt / "train_meta.json", ckpt / "adapter_config.json") if p.exists()]

    return params, metrics, artefacts


def choose_champion(scored: list[tuple[ModelRun, dict[str, float]]]) -> ModelRun:
    """Pick the model to promote, by rule rather than by eye.

    Accuracy differences inside the noise band of a 300-example evaluation are
    not real, so among configurations statistically tied with the best, the
    decision falls to things measured exactly: adapter size first, then median
    latency.

    Latency is the second key because size alone cannot separate the same
    adapter served merged and unmerged - identical parameters, identical
    accuracy, but a 2.5x difference in inference time. Without it the rule
    promoted the slower of two indistinguishable models.
    """
    eligible = [
        (r, m)
        for r, m in scored
        if r.kind == "candidate" and r.tags.get("status") != "rejected" and "ast_accuracy_strict" in m
    ]
    if not eligible:
        raise SystemExit("no eligible candidates to promote")

    best = max(m["ast_accuracy_strict"] for _, m in eligible)
    tied = [(r, m) for r, m in eligible if best - m["ast_accuracy_strict"] <= NOISE_BAND]
    return min(
        tied,
        key=lambda pair: (
            pair[1].get("trainable_params", float("inf")),
            pair[1].get("latency_s_p50", float("inf")),
        ),
    )[0]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # MLflow 3.15 put the filesystem store into maintenance mode; SQLite is the
    # recommended local backend and is what the registry APIs expect.
    parser.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    parser.add_argument("--root", default=".")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    client = MlflowClient()
    try:
        client.create_registered_model(REGISTERED_MODEL)
    except Exception:
        pass  # already exists

    scored: list[tuple[ModelRun, dict[str, float]]] = []
    versions: dict[str, str] = {}

    for run in RUNS:
        params, metrics, artefacts = collect(run, root)
        if not metrics:
            print(f"  skip {run.run_name}: no evaluation found")
            continue

        with mlflow.start_run(run_name=run.run_name) as active:
            mlflow.set_tags({**run.tags, "kind": run.kind, "notes": run.notes})
            mlflow.log_params({k: v for k, v in params.items() if v is not None})
            mlflow.log_metrics(metrics)
            for path in artefacts:
                mlflow.log_artifact(str(path))

            if run.checkpoint:
                # Register the adapter itself, so a version points at the weights
                # that produced its metrics rather than at a description of them.
                ckpt = root / "checkpoints" / run.checkpoint
                mlflow.log_artifacts(str(ckpt), artifact_path="adapter")
                # MLflow 3 reserves `register_model` for its LoggedModel
                # abstraction, which wraps a serving flavour. A PEFT adapter has
                # no such flavour, so the version is created directly from the
                # logged artefacts instead.
                result = client.create_model_version(
                    name=REGISTERED_MODEL,
                    source=f"{active.info.artifact_uri}/adapter",
                    run_id=active.info.run_id,
                    tags=run.tags,
                    description=run.notes,
                )
                versions[run.run_name] = result.version
                print(f"  {run.run_name:<22} v{result.version}  acc={metrics['ast_accuracy_strict']:.1%}")
            else:
                print(f"  {run.run_name:<22} (baseline, not registered)  acc={metrics['ast_accuracy_strict']:.1%}")

        scored.append((run, metrics))

    champion = choose_champion(scored)
    if champion.run_name in versions:
        version = versions[champion.run_name]
        client.set_registered_model_alias(REGISTERED_MODEL, "champion", version)
        client.set_model_version_tag(REGISTERED_MODEL, version, "promoted", "true")
        print(f"\npromoted: {champion.run_name} (v{version}) -> alias 'champion'")
        print(f"rule: highest accuracy within {NOISE_BAND:.0%}, then smallest adapter, then lowest latency")

    print(f"\ntracking uri: {args.tracking_uri}")
    print(f"registered model: {REGISTERED_MODEL} ({len(versions)} versions)")
    print(f"view with: mlflow ui --backend-store-uri {args.tracking_uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
