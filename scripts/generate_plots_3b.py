#!/usr/bin/env python3
"""Generate publication-ready 3B RTX 3090 comparison figures from committed artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
VAST = ROOT / "analysis" / "vast_3090_3b"
FIG_DIR = VAST / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ARMS = [
    ("off",         "off (3B baseline)",  None,                        "#2E8B57", "-",  "^"),
    ("lazy_wd005",  "lazy (λ=0.05)",      "3090_lazy_3b_wd005_1337",   "#56B4E9", "--", "o"),
    ("lazy_wd010",  "lazy (λ=0.10)",      "3090_lazy_3b_1337",         "#0072B2", "-",  "s"),
    ("eager_wd005", "eager (λ=0.05)",     "3090_eager_3b_wd005_1337",  "#E69F00", "--", "D"),
    ("eager_wd010", "eager (λ=0.10)",     "3090_eager_3b_1337",        "#D55E00", "-",  "x"),
]

BASELINE_3B_ZEROSHOT = {
    "hellaswag_acc_norm": 32.60,
    "piqa_acc": 64.85,
    "arc_easy_acc": 54.63,
    "arc_challenge_acc_norm": 26.37,
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def get_eval_metric(results: dict, task: str, metric: str) -> tuple[float, float]:
    tdict = results[task]
    val = tdict.get(metric, tdict.get(f"{metric},none"))
    err = tdict.get(f"{metric}_stderr", tdict.get(f"{metric}_stderr,none", 0.0))
    if val is None:
        raise KeyError(f"Metric {metric} not found in {task}: {list(tdict.keys())}")
    return 100.0 * float(val), 100.0 * float(err or 0.0)


def plot_fig1_p2() -> None:
    init_p2 = load_json(ROOT / "analysis" / "p2_init_buckets.json")
    off_p2 = load_json(ROOT / "analysis" / "p2_baseline_buckets.json")

    p2_data = {"off": off_p2}
    for key, _, folder, _, _, _ in ARMS:
        if folder:
            p2_data[key] = load_json(VAST / folder / "p2_stats.json")

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.5))

    # (a) Trajectory over 3B training
    ax = axes[0]
    ax.axhline(init_p2["ratio_median"], color="#777777", ls=":", lw=1.2, label="init (step 0)")
    ax.axhline(off_p2["ratio_median"], color="#2E8B57", ls="-.", lw=1.3, label=f"off 3B final ({off_p2['ratio_median']:.3f})")
    for key, label, folder, color, ls, marker in ARMS:
        if not folder:
            continue
        events = [e for e in load_jsonl(VAST / folder / "metrics.jsonl") if e.get("event") == "ple_diagnostics"]
        if not events:
            continue
        steps = [e["step"] for e in events]
        ratios = [e["ratio_median"] for e in events]
        ax.plot(steps, ratios, label=label, color=color, ls=ls, lw=1.7,
                marker=marker, ms=3.2, markevery=max(1, len(steps) // 12))
    ax.set_title("(a) PLE Static/Context Ratio Trajectory (3B)")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Median ratio (static / context RMS)")
    ax.set_ylim(0.03, 0.205)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.01, 0.56))

    # (b) Final 3B ratio by layer (L0-L17)
    ax = axes[1]
    layers = np.arange(len(off_p2["ratio_median_by_layer"]))
    ax.plot(layers, init_p2["ratio_median_by_layer"], color="#777777", ls=":", lw=1.2, label="init (step 0)")
    for key, label, _, color, ls, marker in ARMS:
        ax.plot(layers, p2_data[key]["ratio_median_by_layer"], label=label,
                color=color, ls=ls, lw=1.7, marker=marker, ms=3.8)
    ax.set_title("(b) Final 3B Ratio by Layer (L0–L17)")
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Median ratio")
    ax.set_xticks(range(0, len(layers), 2))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    # (c) Final 3B ratio by token frequency bucket
    ax = axes[2]
    buckets = [
        ("ratio_median_rare", "Rare"),
        ("ratio_median_medium", "Medium"),
        ("ratio_median_frequent", "Frequent"),
        ("ratio_median", "Overall"),
    ]
    x = np.arange(len(buckets))
    series = [("init", "init (step 0)", init_p2, "#999999")] + [
        (k, lbl, p2_data[k], col) for k, lbl, _, col, _, _ in ARMS
    ]
    w = 0.13
    offsets = (np.arange(len(series)) - (len(series) - 1) / 2.0) * w
    for i, (_, lbl, d, col) in enumerate(series):
        vals = [d[k] for k, _ in buckets]
        bars = ax.bar(x + offsets[i], vals, width=w, label=lbl, color=col, alpha=0.92)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax.set_title("(c) Final 3B Ratio by Token Frequency")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in buckets])
    ax.set_ylabel("Median ratio")
    ax.set_ylim(0, max(off_p2["ratio_median_frequent"], off_p2["ratio_median"]) * 1.30)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.0)

    out = FIG_DIR / "fig1_3b_p2_mechanism.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_fig2_curves() -> None:
    summary = load_json(VAST / "summary.json")
    baseline_ce = summary["baseline_3b_ce"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.5))
    val_series: dict[str, dict[int, float]] = {}
    cooldown_step = None

    for key, label, folder, color, ls, marker in ARMS:
        if not folder:
            continue
        events = load_jsonl(VAST / folder / "metrics.jsonl")
        tr = [(e["step"], e["loss"]) for e in events if e.get("event") == "train" and "loss" in e]
        va = [(e["step"], e["loss"]) for e in events if e.get("event") == "validation" and "loss" in e]
        if cooldown_step is None:
            for e in events:
                if e.get("event") == "train" and str(e.get("stage", "")).startswith("decay"):
                    cooldown_step = e["step"]
                    break
        val_series[key] = dict(va)

        if tr:
            s, y = zip(*tr)
            win = max(1, min(15, len(y) // 40))
            if win > 1:
                y_sm = np.convolve(y, np.ones(win) / win, mode="valid")
                s_sm = s[win - 1:]
            else:
                s_sm, y_sm = s, y
            axes[0].plot(s_sm, y_sm, label=label, color=color, ls=ls, lw=1.4, alpha=0.9)
        if va:
            s, y = zip(*va)
            axes[1].plot(s, y, label=label, color=color, ls=ls, lw=1.6,
                         marker=marker, ms=3.0, markevery=max(1, len(s) // 12))

    axes[0].set_title("(a) Training Loss (3B Runs)")
    axes[0].set_xlabel("Training step")
    axes[0].set_ylabel("Cross-Entropy (nat)")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, loc="upper right")

    axes[1].axhline(baseline_ce, color="#2E8B57", ls="-.", lw=1.3, label=f"off 3B final ({baseline_ce:.4f})")
    if cooldown_step is not None:
        axes[1].axvline(cooldown_step, color="#666666", ls=":", lw=1.1, label=f"cooldown start ({cooldown_step})")
    axes[1].set_title("(b) Validation Loss (Zoom: Cooldown Region)")
    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Validation Cross-Entropy (nat)")
    if val_series.get("lazy_wd005"):
        max_step = max(val_series["lazy_wd005"].keys())
        zoom_start = max(0, (cooldown_step - 1500) if cooldown_step else (max_step - 6000))
        axes[1].set_xlim(zoom_start, max_step + 300)
        tail_vals = [v for d in val_series.values() for st, v in d.items() if st >= zoom_start]
        if tail_vals:
            axes[1].set_ylim(min(min(tail_vals), baseline_ce) - 0.015, max(tail_vals) + 0.015)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, loc="upper right")

    # (c) Validation Δ: lazy - eager over 3B
    ax = axes[2]
    ax.axhspan(-0.005, 0.005, color="#CCCCCC", alpha=0.35, label="±0.005 practical margin")
    ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
    if cooldown_step is not None:
        ax.axvline(cooldown_step, color="#666666", ls=":", lw=1.1, label=f"cooldown start ({cooldown_step})")
    for ka, kb, lbl, col, ls, mk in [
        ("lazy_wd005", "eager_wd005", "lazy − eager (λ=0.05)", "#56B4E9", "--", "o"),
        ("lazy_wd010", "eager_wd010", "lazy − eager (λ=0.10)", "#0072B2", "-",  "s"),
    ]:
        common = sorted(set(val_series.get(ka, {})).intersection(val_series.get(kb, {})))
        if common:
            diffs = [val_series[ka][s] - val_series[kb][s] for s in common]
            ax.plot(common, diffs, label=lbl, color=col, ls=ls, lw=1.6,
                    marker=mk, ms=3.2, markevery=max(1, len(common) // 12))
    ax.set_title("(c) Validation Δ: lazy − eager over 3B")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Δ Validation CE (nat; negative = lazy better)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper right")

    out = FIG_DIR / "fig2_3b_training_curves.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_fig3_bootstrap() -> None:
    unc_path = VAST / "uncertainty_3b.json"
    if not unc_path.exists():
        print(f"[SKIP] {unc_path} not found")
        return

    unc = load_json(unc_path)
    panel_specs = [
        ("lazy_wd005 - off",        "lazy (λ=0.05) − off"),
        ("lazy_wd010 - off",        "lazy (λ=0.10) − off"),
        ("eager_wd005 - off",       "eager (λ=0.05) − off"),
        ("eager_wd010 - off",       "eager (λ=0.10) − off"),
        ("lazy_wd005 - eager_wd005", "lazy − eager (λ=0.05)"),
        ("lazy_wd010 - eager_wd010", "lazy − eager (λ=0.10)"),
    ]
    buckets = [
        ("rare",     "Rare\n(5,531)"),
        ("medium",   "Medium\n(16,349)"),
        ("frequent", "Frequent\n(240,264)"),
        ("total",    "Total\n(262,144)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 7.8))
    for idx, (key, title) in enumerate(panel_specs):
        ax = axes[idx // 3][idx % 3]
        entry = unc["pairs"][key]
        ax.axvspan(-0.005, 0.005, color="#CCCCCC", alpha=0.35, label="±0.005 practical margin")
        ax.axvline(0.0, color="#222222", ls="--", lw=1.0, label="No difference (Δ = 0)")
        y_pos = np.arange(len(buckets))[::-1]

        for y, (bk, _) in zip(y_pos, buckets):
            r = entry[bk]
            delta, lo, hi = r["delta"], r["ci95"][0], r["ci95"][1]
            p_holm = unc["family"][f"{key}/{bk}"]["p_holm"]
            unadj_sig = (lo > 0) or (hi < 0)
            holm_sig = p_holm < 0.05

            if holm_sig:
                col = "#C0392B"
                star = f" ** (Holm {p_holm:.3f})"
            elif unadj_sig:
                col = "#D55E00"
                star = f" * (Holm {p_holm:.2f})"
            else:
                col = "#0072B2"
                star = ""

            ax.errorbar(delta, y, xerr=[[delta - lo], [hi - delta]], fmt="o",
                        color=col, ecolor=col, capsize=3.5, lw=1.7, ms=5.0)
            ax.text(hi + 0.0009, y, f"Δ={delta:+.4f}{star}", va="center", fontsize=7.3,
                    fontweight="bold" if holm_sig else "normal", color="#222222")

        tost_ok = entry["total"]["inside_delta_min_90"]
        ax.set_yticks(y_pos)
        ax.set_yticklabels([lbl for _, lbl in buckets])
        ax.set_title(f"{title}  [equivalence at ±0.005: {'shown' if tost_ok else 'not shown'}]")
        ax.set_xlabel("Δ Cross-Entropy (nat; negative = first arm better)")
        ax.grid(axis="x", alpha=0.25)
        ax.set_xlim(-0.038, 0.065)

    fig.suptitle(
        "3B Paired Sequence-Level Bootstrap (95% CI, 10,000 resamples, seed 1337) — "
        "grey band: ±0.005 practical margin; * unadjusted 95% CI excludes 0; ** Holm-significant across 24 tests (p < 0.05)",
        fontsize=10.5, y=1.01
    )
    plt.tight_layout()
    out = FIG_DIR / "fig3_3b_bootstrap_deltas.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


def plot_fig4_zeroshot() -> None:
    tasks = [
        ("hellaswag",     "acc_norm", "HellaSwag\n(acc_norm)",     "hellaswag_acc_norm"),
        ("piqa",          "acc",      "PIQA\n(acc)",               "piqa_acc"),
        ("arc_easy",      "acc",      "ARC-Easy\n(acc)",           "arc_easy_acc"),
        ("arc_challenge", "acc_norm", "ARC-Challenge\n(acc_norm)", "arc_challenge_acc_norm"),
    ]
    evals = {}
    for key, _, folder, _, _, _ in ARMS:
        if folder:
            evals[key] = load_json(VAST / folder / "evaluation.json")

    fig, ax = plt.subplots(figsize=(13.0, 4.8))
    x = np.arange(len(tasks) + 1)
    w = 0.155
    offsets = (np.arange(len(ARMS)) - (len(ARMS) - 1) / 2.0) * w

    for i, (key, label, folder, color, _, _) in enumerate(ARMS):
        vals, errs = [], []
        for tkey, mkey, _, bkey in tasks:
            if key == "off":
                vals.append(BASELINE_3B_ZEROSHOT[bkey])
                errs.append(0.0)
            else:
                v, e = get_eval_metric(evals[key]["results"], tkey, mkey)
                vals.append(v)
                errs.append(e)
        macro = float(np.mean(vals))
        macro_err = float(np.sqrt(np.sum(np.square(errs))) / len(errs)) if any(errs) else 0.0
        vals.append(macro)
        errs.append(macro_err)

        bars = ax.bar(
            x + offsets[i], vals, width=w,
            yerr=errs if any(errs) else None, capsize=2.5,
            label=label, color=color, alpha=0.92,
            error_kw={"lw": 0.9, "ecolor": "#333333"},
        )
        for bar, v, e in zip(bars, vals, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + e + 0.7, f"{v:.1f}%",
                    ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl, _ in tasks] + ["Macro Mean\n(4 tasks)"])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 77)
    ax.set_title("3B Zero-Shot Benchmarks (15,428 examples, limit=null, truncated=0)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper right", ncol=3)

    out = FIG_DIR / "fig4_3b_zeroshot_benchmarks.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"[OK] Saved {out}")


if __name__ == "__main__":
    plot_fig1_p2()
    plot_fig2_curves()
    plot_fig3_bootstrap()
    plot_fig4_zeroshot()
