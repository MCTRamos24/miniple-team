# Full 3B-token PLE decay campaign on RTX 3090 (Vast.ai)

Status: **completed** (all 4 runs finished 18,310 updates / 2,999,910,400 training targets on seed 1337).
Checkpoints (`final_l3_mix.pt`, 1,407,273,927 bytes each) remain excluded from Git; all logs, metric streams, plots, evaluation JSONs, and provenance records are versioned here.

## Setup and provenance

- **Hardware (training & CE/bucket evaluation):** 1 × NVIDIA GeForce RTX 3090 (24 GB) rented on-demand on Vast.ai (`host:151822`, `m:81287`, Czechia, CZ). Full `nvidia-smi -q` output: [hardware_vast_3090.txt](hardware_vast_3090.txt).
- **Software environment:** PyTorch `2.8.0+cu128`, Python 3.12, `tokenizers==0.23.2` (pinned to match the course baseline), FlashAttention `2.8.3.post1`, Liger `0.8.4`. Full freeze: [environment_vast_3090.txt](environment_vast_3090.txt).
- **Source revision:** `b5c9ad79ad61e030ec0042e9473e2de242d21c36` ([git_revision_vast_3090.txt](git_revision_vast_3090.txt)).
- **Data parity:** Canonical `data/ultrafineweb_3b` reconstructed with `prepare_data.py`; all 6 entries in `baselines/3b/data.sha256` (`stage1_l2.bin`, `decay_l2.bin`, `decay_l3_qa.bin`, `decay_l3_style.bin`, `val_l2.bin`, `tokenizer.json`) verified `OK` before training.
- **Control arm:** Unchanged assignment 3B baseline (`baselines/3b/`, `off`, CE `3.0082439556717873`, seed 1337). Per `docs/PROTOCOL.md`, retraining `off` is not required for Track A/B once all canonical training-stream SHA256s match. Software/hardware differences between the course 3090 and Vast.ai 3090 are disclosed above.
- **Global optimizer settings:** Unchanged across all runs (`weight_decay = 0.1` for Muon, `0.0` built-in for AdamW, `lr = 6e-4`, `muon_lr = 8e-4`, `micro_batch = 20`, `grad_accum = 4`, `seq_len = 2048`, `seed = 1337`, `bf16`, `flash`, `liger`, `sampled-softmax pr360` with full softmax at cooldown).
- **Zero-shot evaluation backend:** Run on Google Colab GPU with PyTorch `sdpa` (same pinned dataset revisions, `limit: null`, `truncated_requests: 0`, 15,428 total examples per checkpoint). The four `evaluation.json` files were saved verbatim from the Colab output.

## Results (2,999,910,400 tokens, seed 1337)

### Primary metric, bucket CE, and P2 static/context ratio

| Arm | `ple_decay` | $\lambda$ | Frozen Val CE (BF16) ↓ | $\Delta$ vs `off` | Perplexity ↓ | Rare CE | Medium CE | Frequent CE | `ratio_med` | L0 | L17 | Trainer hrs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off` (baseline 3B) | `off` | `0.00` | **`3.008244`** | — | `20.2518` | — | — | — | `0.1876` | `0.1084` | `0.5679` | `10.58` |
| `3090_lazy_3b_wd005_1337` | `lazy` | `0.05` | `3.009126` | `+0.000882` | `20.2697` | `5.1748` | `4.6611` | `2.8467` | `0.1512` | `0.0866` | `0.4490` | `10.59` |
| `3090_lazy_3b_1337` | `lazy` | `0.10` | `3.009952` | `+0.001708` | `20.2864` | `5.1574` | `4.6686` | `2.8476` | `0.1236` | `0.0706` | `0.3478` | `10.69` |
| `3090_eager_3b_wd005_1337` | `eager` | `0.05` | `3.011319` | `+0.003075` | `20.3142` | `5.1694` | `4.6659` | `2.8491` | `0.1314` | `0.0746` | `0.3873` | `10.60` |
| `3090_eager_3b_1337` | `eager` | `0.10` | `3.012137` | `+0.003893` | `20.3308` | `5.1639` | `4.6609` | `2.8506` | `0.0927` | `0.0543` | `0.2508` | `10.60` |

### Zero-shot benchmarks (15,428 examples, `truncated_requests: 0`)

| Arm | HellaSwag `acc_norm` | PIQA `acc` | ARC-Easy `acc` | ARC-Challenge `acc_norm` |
|---|---:|---:|---:|---:|
| `off` (baseline 3B) | `32.60%` | `64.85%` | `54.63%` | **`26.37%`** |
| `3090_lazy_3b_wd005_1337` (`lazy`, `0.05`) | `32.82%` (±0.47%) | `64.47%` (±1.12%) | `53.58%` (±1.02%) | `26.11%` (±1.28%) |
| `3090_lazy_3b_1337` (`lazy`, `0.10`) | `32.57%` (±0.47%) | **`65.23%`** (±1.11%) | `54.17%` (±1.02%) | `25.85%` (±1.28%) |
| `3090_eager_3b_wd005_1337` (`eager`, `0.05`) | **`32.86%`** (±0.47%) | `64.09%` (±1.12%) | `53.03%` (±1.02%) | `25.34%` (±1.27%) |
| `3090_eager_3b_1337` (`eager`, `0.10`) | `32.79%` (±0.47%) | `65.07%` (±1.11%) | **`54.84%`** (±1.02%) | `26.11%` (±1.28%) |

## Key findings and limitations

1. **Monotonic dose-response against `off`:** At the full 3B budget, every tested PLE decay configuration increases validation CE slightly relative to the unchanged `off` control (`off < lazy 0.05 < lazy 0.10 < eager 0.05 < eager 0.10`), and the exact same monotonic ordering appears on the `frequent` bucket (which accounts for 91.7% of validation targets).
2. **`lazy` protects rare rows better than `eager` even at stronger global shrinkage:** `lazy` (`λ = 0.10`) reaches a lower overall static/context ratio (`0.1236`) than `eager` (`λ = 0.05`, `0.1314`), yet achieves better validation CE (`3.009952` vs `3.011319`) while preserving a higher rare-token ratio (`0.1189` vs `0.1098`).
3. **Zero-shot benchmarks are within statistical noise:** Every difference vs `off` falls inside 1–1.6 standard errors, consistent with the small 0.9–3.9 millinat CE differences.
4. **Limitations:** Single training seed (`1337`) per arm; `off` baseline metrics come from the supplied assignment 3B run rather than a newly retrained Vast.ai control; zero-shot evaluation used Colab `sdpa` instead of `flash`. Total training wall time across the four new 3B runs was **42.48 GPU-hours** (`start` to `complete` events in `metrics.jsonl`).
