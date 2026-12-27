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
| `off` (baseline 3B) | `off` | `0.00` | **`3.008244`** | — | `20.2518` | `5.1550`* | `4.6559`* | `2.8465`* | `0.1876` | `0.1084` | `0.5679` | `10.58` |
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

1. **Observed ordering, not a dose-response:** At the full 3B budget every tested PLE decay configuration ends with a slightly higher validation CE than `off` (`off < lazy 0.05 < lazy 0.10 < eager 0.05 < eager 0.10`, +0.0009 to +0.0039 nats), and the same ordering appears on the `frequent` bucket (91.7% of validation targets). With one seed per arm, and in-training validation differences between two identical `off` runs of up to 0.0050 nats from update 2000 on (0.0067 over all 14 common updates; `analysis/modal_600m_wd005/off_replicate_noise.json`), this ordering is not evidence of a dose-response.
2. **Rare-token ratio:** `lazy` (`λ = 0.10`) ends with a lower overall static/context ratio (`0.1236`) than `eager` (`λ = 0.05`, `0.1314`), a slightly lower validation CE (`3.009952` vs `3.011319`) and a higher rare-token ratio (`0.1189` vs `0.1098`). This is a single-seed observation, not a demonstrated protective effect of `lazy` (the matched `lazy − eager` total at `λ = 0.10` has Holm `p = 1.0`).
3. **Zero-shot benchmarks are within statistical noise:** Every difference vs `off` falls inside 1–1.6 standard errors, consistent with the small 0.9–3.9 millinat CE differences.
4. **Limitations:** Single training seed (`1337`) per arm; `off` baseline metrics come from the supplied assignment 3B run rather than a newly retrained Vast.ai control; zero-shot evaluation used Colab `sdpa` instead of `flash`. Total training wall time across the four new 3B runs was **42.48 GPU-hours** (`start` to `complete` events in `metrics.jsonl`).

*Baseline 3B (`off`) per-bucket CE was scored on Google Colab NVIDIA L4 (`cuda`, `bf16`, temporary `sdpa`+`chunked` copy, `baseline_3b_bucket_ce.json`, total CE `3.008091`, offset `-0.000153` nat vs official `3.008244`).

## Paired Bootstrap, TOST Equivalence, and Holm Analysis (M3)

Paired sequence-level bootstraps (`10,000` resamples across 128 frozen validation sequences, seed `1337`; validation-set sampling uncertainty only, single training seed per arm) were computed via `scripts/compare_bucket_ce.py` and `scripts/uncertainty_3b.py` (`uncertainty_3b.json`, 24-test Holm family across 6 primary pairs × 4 buckets):

| Comparison ($\Delta = \text{CE}_B - \text{CE}_A$) | Total $\Delta$ (nat; bucket CE, `off` scored on L4, offset −0.000153) | 95% CI | 90% CI (TOST vs $\pm 0.005$) | Equivalence (TOST) | `p_Holm` (total) | Notable bucket |
|---|---:|---:|---:|:---:|---:|---|
| `lazy (0.05) − off` | `+0.000897` | `[-0.001560, +0.003323]` | `[-0.001176, +0.002954]` | **shown** | `1.0000` | All buckets cross 0 |
| `lazy (0.10) − off` | `+0.001801` | `[-0.000845, +0.004343]` | `[-0.000430, +0.003945]` | **shown** | `1.0000` | All buckets cross 0 |
| `eager (0.05) − off` | `+0.003270` | `[+0.000910, +0.005551]` | `[+0.001293, +0.005223]` | not shown | `0.1276` | `frequent` `+0.002558` (unadj. `p=0.034`, Holm `0.684`) |
| `eager (0.10) − off` | `+0.004179` | `[+0.001658, +0.006677]` | `[+0.002084, +0.006283]` | not shown | **`0.0288`** | `frequent` `+0.004014` (**Holm `0.0322`**) |
| `lazy − eager` ($\lambda=0.05$) | `-0.002373` | `[-0.004607, -0.000125]` | `[-0.004214, -0.000500]` | **shown** | `0.7596` | `frequent` `-0.002387` (unadj. `p=0.039`, Holm `0.733`) |
| `lazy − eager` ($\lambda=0.10$) | `-0.002378` | `[-0.004886, +0.000146]` | `[-0.004506, -0.000273]` | **shown** | `1.0000` | `frequent` `-0.002965` (unadj. `p=0.015`, Holm `0.319`) |

* **Takeaway:** Both `lazy` configurations have 90% intervals inside the `±0.005` margin relative to `off` (equivalence shown). For both `eager` configurations equivalence is **not shown**: the upper 90% bound exceeds `0.005`, but the 95% intervals still include differences below `0.005`, so this is not evidence that `eager` is worse by more than the margin. `eager (λ = 0.10) − off` has Holm `p = 0.029` on total and `0.032` on frequent CE; these p-values cover validation-sequence sampling only, with one training seed per arm and an `off` control that is the supplied assignment run (different host, software and bucket-CE backend), so they do not establish a real degradation. Rare-token intervals ($n = 5,531$) remain ~`0.05` nat wide and inconclusive.
* **Figures (`scripts/generate_plots_3b.py`):** `figures/fig1_3b_p2_mechanism.png`, `figures/fig2_3b_training_curves.png`, `figures/fig3_3b_bootstrap_deltas.png`, `figures/fig4_3b_zeroshot_benchmarks.png`.
