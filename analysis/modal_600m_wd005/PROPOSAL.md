# Half-decay 600M experiment proposal

- Primary track: A, bounded diagnostic only; not the final 3B assignment endpoint.
- Question: does weaker regularization preserve useful PLE-table capacity?
- Arms: off, eager lambda=0.05, lazy lambda=0.05; fresh initialization, seed 1337.
  The PLE coefficient is ignored in off. Global/Muon decay remains 0.1.
- Smallest change: halve PLE decay relative to the existing 0.1 runs; retain the
  original model, optimizer, 3B schedule, logical batches/source order and corpus.
- Exposure budget: 3662 updates x 163840 = 599982080 training targets per arm.
  Context 2048; BF16; same FlashAttention/Liger and compile settings.
- Primary metric: full-vocabulary next-token CE on frozen 128 x 2048 validation,
  measured at the common scheduled grid and at the exact diagnostic stop.
  Sampled-softmax training losses and PLE diagnostics are separate measurements.
- Hypothesis: the 0.05 arms may preserve a larger static/context ratio than 0.1
  while improving CE relative to off. Worse/indistinguishable CE falsifies a useful
  quality gain at this budget; do not infer a better final 3B model from this pilot.
- Historical comparison: only use existing 0.1 metrics at common scheduled
  endpoints through update 3500 (573440000 tokens). No interpolation, comparing
  600M against 1B, or invented 600M checkpoint. Off provides the common new control.
- Correctness: unchanged training sources, canonical stream hashes, frozen
  tokenizer/validation, original 1B default argv, new argv parser and real process
  deadline. Follow with the existing short startup/first scheduled validation;
  each arm is itself a bounded pilot and stops on failure.
- Compute: one A10 at a time, sequential off/eager/lazy, 4-core/16-GiB caps.
  Total authorized allocation is $11 for all arms, not $11 each. Current base
  price basis is in the launcher; $0.60 is reserved outside its shared resource
  window. The absolute deadline is fixed once, cannot renew on re-invocation,
  and includes queue/preflight conservatively. It is an operating guard, not a
  provider-enforced invoice cap. No automatic replay/resume or paid retry.
- Failure policy: preserve every failed/partial arm and checkpoint/log. Stop the
  sequence on preemption, runtime failure or budget exhaustion; do not quietly
  restart from scratch or falsify token counts. A partial campaign is possible.
- Artifacts: exact commands, training/launcher hashes, software/GPU identity,
  metrics, subprocess timers, remote checkpoint hashes and campaign receipt.
  Use templates/result.json and templates/REPORT.md for measured follow-up;
  actual GPU-hours, checkpoint hashes and scores remain null until measured.

Treatment selection follows the observed coefficient-0.1 development results.
This is an exploratory public-validation study, not an untouched-test claim.
