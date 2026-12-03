# Eager/lazy comparison at approximately 1B tokens

## Question and claim

Completed bounded diagnostic of eager versus lazy PLE decay (lambda 0.1).
Both start from random weights with seed 1337 and consume exactly 999,915,520
training targets in 6103 updates. This is not a full-budget Track A result.

## Method and reproduction

Both models have 146,496,016 parameters. The original 3B learning-rate
schedule is retained, with an early stop before cooldown. Training used one
Modal A10G sequentially, BF16, effective batch 163840, and context 2048.
Commands and environment: eager_training_config.json and lazy_training_config.json.
Training source hashes and times: training_summary.json.

Bucket evaluation uses scripts/evaluate_bucket_ce.py, CPU fp32, batch size 1,
and all 128 x 2048 frozen targets. Target-token frequency buckets use the
fixed 3B corpus counts in analysis/token_counts_3b.npy, not counts recomputed
from the shorter run. Raw reports include checkpoint, counts, validation,
and tokenizer hashes; evaluation_provenance.json records evaluator sources.

## Results

CE in nats; lower is better. Delta = lazy minus eager.

| Target bucket | Targets | Eager CE | Lazy CE | Delta |
|---|---:|---:|---:|---:|
| rare | 5531 | 4.97501846 | 4.97048809 | -0.00453036 |
| medium | 16349 | 4.67615017 | 4.68026555 | 0.00411538 |
| frequent | 240264 | 3.20074697 | 3.19983902 | -0.00090796 |
| unseen | 0 | not measurable | not measurable | not measurable |

Total CPU FP32 CE: eager 3.3301982010, lazy 3.3295271004; delta -0.0006711006.

## Interpretation and limitations

The bucket-weighted total passes the <=1e-6 CPU agreement check against
train.evaluate() for each checkpoint. The unseen bucket has no validation
targets, so its CE is not measurable. Rare targets are only 5531 and share
context within sequences. No uncertainty estimate, bootstrap, repeated seed,
or statistical significance claim is made. Neither run reaches the course
CE target at this endpoint. A matched off arm at 1B and full-budget results
are absent; this pair does not establish a win over no PLE decay.

## Cost and artifact index

Training times and GPU-hours for these two arms are in training_summary.json;
prior pilots and 300M runs are excluded and must be reconciled separately
for a full project cost. No new GPU was allocated for bucket evaluation.
CPU evaluation timing is included in each result JSON.

Versionable numerical evidence: eager_bucket_ce.json, lazy_bucket_ce.json,
bucket_comparison.json, eager_result.json, lazy_result.json.
Checkpoints remain in ignored runs/eval_1b/<mode>/latest.pt and on
miniple-data:/runs/compare_1b_<mode>_a0b90dc5830a/latest.pt.
Do not add checkpoints to Git.
