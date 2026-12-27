# 600M PLE half-decay campaign

Status: all three training arms completed on 2026-12-09; off/eager/lazy, seed 1337, 599982080 tokens per arm,
PLE coefficient 0.05. Original 3B schedule and all other optimizer settings
retained. See PROPOSAL.md and *_planned.json for the comparison planned before training.

CPU preflight: `modal run scripts/modal_600m.py --check-only`.
Authorized submission: `modal run --detach scripts/modal_600m.py --budget-usd 11`.
The local CLI streams logs; the detached cloud coordinator owns the sequence.
Do not launch a duplicate to reconnect. Use the receipt/app URL to inspect it.

Total budget is shared across all three arms. Public base prices checked
2026-12-08: https://modal.com/pricing . GPU plus capped CPU/RAM and coordinator
cost basis is $1.314405/hour. With an $0.60 reserve, the $11 allocation allows
28484 seconds (about 7h55m) of shared wall time, conservatively including queues
and preflight. Setup/teardown are covered by the reserve; this is not a guaranteed
billing cap. Preemption can make the campaign incomplete. Do not retry with a
renewed budget without a new allocation. No 3090 time or extra seed is authorized.

Output: miniple-data:/runs/compare_600m_wd005_<mode>_<campaign_id>/.
Completed arms retain latest.pt and checkpoint.sha256 on Modal. Checkpoints,
training data and environments remain excluded from Git. Small analysis records,
receipts and source hashes are versionable. Only measured trainer diagnostics are reported here; independent evaluation remains pending.

Campaign: f1e8e4a4747c; app: https://modal.com/apps/ccsimonepandolfi/main/ap-NnihNaL7pOM4rI9lofZIp4 .
Shared operating deadline (Europe/Rome): 2026-12-09T04:28:10.514760+01:00.
See campaign.json and launch_f1e8e4a4747c.json; trainer diagnostics are now recorded in training_summary.json and comparison.json; independent saved-checkpoint evaluation remains pending.

## Completion and interpretation

| Arm | Final trainer BF16 CE | Updates | Training targets |
|---|---:|---:|---:|
| off | 3.4299050719 | 3662 | 599,982,080 |
| eager | 3.4307746887 | 3662 | 599,982,080 |
| lazy | 3.4275905713 | 3662 | 599,982,080 |

All three arms finished at 3662 updates / 599982080 tokens, without resume,
preemption or process-budget timeout in the recorded campaign. Final trainer
BF16 CE: off 3.4299050719, eager 3.4307746887, lazy 3.4275905713.
Lazy is lowest in this one endpoint measurement; this is not a robust winner.
All training-source hashes/data fingerprints match and global decay stayed 0.1.
Remote checkpoint hashes are recorded; no weights were downloaded by this check.

At the common scheduled update 3500, the repeated off control differs by about
-0.005023 CE from the previous off run even though PLE decay is disabled in both.
CPU caps, instance/kernel numerical variation and any environment differences
must be considered before attributing cross-campaign differences to lambda.
For historical 0.1 comparison use only common measured scheduled endpoints;
never compare these 600M final diagnostics with the old final 1B score.
Independent checkpoint CE, bucket/P2 diagnostics, paired comparisons and full
benchmarks remain pending. Billing balance was not read or inferred from timers.

## Recover and verify a checkpoint

The weights remain on Modal and are excluded from Git. With access to the
same Modal workspace, run from the repository root (choose off/eager/lazy):

```bash
mode=off
mkdir -p "runs/eval_600m_wd005/$mode"
modal volume get miniple-data "/runs/compare_600m_wd005_${mode}_f1e8e4a4747c/latest.pt" "runs/eval_600m_wd005/$mode/latest.pt"
cp "analysis/modal_600m_wd005/${mode}_checkpoint.sha256" "runs/eval_600m_wd005/$mode/checkpoint.sha256"
(cd "runs/eval_600m_wd005/$mode" && shasum -a 256 -c checkpoint.sha256)
```

A successful local SHA256 check verifies download integrity; independent
checkpoint evaluation remains a separate step. The numeric results here are
the trainer's frozen full-vocabulary diagnostics, not the sampled training loss.
The *_planned.json records preserve the pre-run plan; measured state is in
*_result.json, training_summary.json and the original metric streams.
