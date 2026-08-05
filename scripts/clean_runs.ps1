# Re-measures the three local runs on an idle GPU.
#
# The earlier local latencies were taken while a game held VRAM and competed for
# the device, so p50/p95 from those runs are not usable. Accuracy is unaffected
# (greedy decoding is deterministic under contention) but latency feeds the
# cost-per-call comparison, so it has to be re-taken on a quiet machine.
#
# All three use 4-bit loading, matching how the model would actually be deployed
# on a 6 GB card, so the latencies are comparable across rows.

$py = ".\.venv\Scripts\python.exe"
$common = @("--data","data/eval/bfcl.jsonl","--model","local","--limit","300","--seed","42")

Write-Output "=== 1/3 zero-shot (clean latency) ==="
& $py scripts/run_eval.py @common --model-id "Qwen/Qwen2.5-1.5B-Instruct" --tag "qwen1.5b-base-zeroshot-clean"

Write-Output "=== 2/3 few-shot 3 (confound fixed) ==="
& $py scripts/run_eval.py @common --model-id "Qwen/Qwen2.5-1.5B-Instruct" --fewshot 3 --fewshot-source "data/train/mix_hn.jsonl" --tag "qwen1.5b-base-fewshot3-clean"

Write-Output "=== 3/3 fine-tune v2, merged (clean latency) ==="
& $py scripts/run_eval.py @common --model-id "checkpoints/qwen1.5b-r16-hn-merged" --tag "qwen1.5b-ft-hn-merged"

Write-Output "=== ALL CLEAN RUNS COMPLETE ==="
