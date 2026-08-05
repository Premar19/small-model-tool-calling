# Overnight LoRA ablation sweep.
#
# Everything except the varied parameter matches the v2 run (rank 16, all
# modules, 70.7%), which serves as the reference point: same data, same seed,
# same batch/accumulation, same eval set. Changing batch size to go faster would
# have made the runs incomparable, so it stays at 4/4.
#
# Each config trains, merges, then evaluates, so results are ready in the
# morning rather than needing a second pass. Roughly 4.5 h per config.
#
#   1. rank 8,  all modules      - is half the rank enough?
#   2. rank 64, all modules      - does more capacity help, or overfit?
#   3. rank 16, attention only   - do the MLP projections earn their place?
#
# Runs are independent: a failure in one does not stop the others.

$py = ".\.venv\Scripts\python.exe"
$train = @("--train","data/train/mix_hn.jsonl","--val","data/train/mix_hn_val.jsonl",
           "--batch-size","4","--grad-accum","4","--report-to","wandb")
$evalArgs = @("--data","data/eval/bfcl.jsonl","--model","local","--limit","300","--seed","42")

# First, a cheap check that costs ~35 min: 4 exemplars gives one per category,
# including abstention. The 3-shot run had to drop abstention (3 slots, 4
# categories) and its abstention accuracy fell 83.8% -> 67.7% as a result. This
# isolates whether the abstention exemplar is what carries that.
Write-Output "===== EVAL few-shot 4 (one exemplar per category) ====="
& $py scripts/run_eval.py @evalArgs --model-id "Qwen/Qwen2.5-1.5B-Instruct" --fewshot 4 --fewshot-source "data/train/mix_hn.jsonl" --tag "qwen1.5b-base-fewshot4-clean"

$configs = @(
    @{ name = "r8";        rank = "8";  modules = "all" },
    @{ name = "r64";       rank = "64"; modules = "all" },
    @{ name = "r16-attn";  rank = "16"; modules = "attn" }
)

foreach ($c in $configs) {
    $tag = "qwen1.5b-$($c.name)"
    $ckpt = "checkpoints/$tag"
    $merged = "$ckpt-merged"

    Write-Output "===== TRAIN $tag (rank $($c.rank), modules $($c.modules)) ====="
    $extra = @()
    if ($c.modules -eq "attn") { $extra = @("--attn-only") }
    # alpha tracks 2x rank, the convention the reference run used
    $alpha = [int]$c.rank * 2

    & $py scripts/train.py @train --rank $c.rank --alpha $alpha --out $ckpt @extra
    if ($LASTEXITCODE -ne 0) { Write-Output "TRAIN FAILED for $tag - skipping to next"; continue }

    Write-Output "===== MERGE $tag ====="
    & $py scripts/merge_adapter.py --adapter $ckpt --out $merged
    if ($LASTEXITCODE -ne 0) { Write-Output "MERGE FAILED for $tag - skipping eval"; continue }

    Write-Output "===== EVAL $tag ====="
    & $py scripts/run_eval.py @evalArgs --model-id $merged --tag $tag

    Write-Output "===== DONE $tag ====="
}

Write-Output "===== SWEEP COMPLETE ====="
