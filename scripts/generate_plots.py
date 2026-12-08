#!/usr/bin/env python3
"""Generate publication-ready figures for the 1B PLE weight-decay study.

Reads strictly from committed artifacts under analysis/ and analysis/modal_1b/.
"""

from pathlib import Path
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = ROOT / "analysis"
MODAL_DIR = ANALYSIS_DIR / "modal_1b"
FIG_DIR = MODAL_DIR / "figures"

ARM_ORDER = ("off", "eager", "lazy")
COLORS = {
    "init": "#666666",
    "off": "#2E8B57",
    "eager": "#D55E00",
    "lazy": "#0072B2",
}
STYLES = {
    "off": {"linestyle": "-", "linewidth": 2.0, "marker": "^", "markersize": 4.0, "zorder": 2},
    "eager": {"linestyle": "-", "linewidth": 2.4, "marker": "o", "markersize": 4.2, "zorder": 3},
    "lazy": {"linestyle": "--", "linewidth": 1.8, "marker": "x", "markersize": 4.5, "zorder": 4},
}
LABELS = {
    "init": "init (step 0)",
    "off": "off (no decay)",
    "eager": "eager",
    "lazy": "lazy",
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_jsonl(path: Path):
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def metrics_path(mode: str) -> Path:
    return MODAL_DIR / f"metrics_{mode}_1b.jsonl"


def plot_p2_mechanism():
    init_p2 = load_json(ANALYSIS_DIR / "p2_init_buckets.json")
    arm_p2 = {m: load_json(MODAL_DIR / f"p2_{m}_1b.json") for m in ARM_ORDER}
    arm_p2 = {k: v for k, v in arm_p2.items() if v is not None}

    if not arm_p2:
        print("[SKIP] fig1_p2_mechanism.png: nessun file p2_*_1b.json trovato.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

    # Panel A: ratio_median trajectory from committed metrics_*_1b.jsonl
    ax = axes[0]
    has_traj = False
    if init_p2:
        ax.axhline(
            init_p2["ratio_median"], color=COLORS["init"], linestyle=":",
            linewidth=1.3, label=LABELS["init"]
        )
    for m in ARM_ORDER:
        events = load_jsonl(metrics_path(m))
        pts = [
            (e["step"], e["ratio_median"])
            for e in events
            if e.get("event") == "ple_diagnostics" and "ratio_median" in e
        ]
        if pts:
            has_traj = True
            pts.sort(key=lambda x: x[0])
            xs, ys = zip(*pts)
            st = STYLES[m]
            ax.plot(
                xs, ys, color=COLORS[m], label=LABELS[m],
                linestyle=st["linestyle"], linewidth=st["linewidth"],
                marker=st["marker"], markersize=st["markersize"] - 0.8,
                zorder=st["zorder"],
            )
    ax.set_title("(a) PLE Static/Context Ratio Trajectory")
    ax.set_xlabel("Training step")
    ax.set_ylabel("Median ratio (static / context RMS)")
    ax.grid(alpha=0.25)
    if has_traj:
        ax.legend(frameon=False)
    else:
        ax.text(
            0.5, 0.5, "metrics_*_1b.jsonl non trovato in analysis/modal_1b/",
            ha="center", va="center", transform=ax.transAxes, color="#666"
        )

    # Panel B: Layer-wise ratio_median (L0..L17)
    ax = axes[1]
    if init_p2 and "ratio_median_by_layer" in init_p2:
        layers = np.arange(len(init_p2["ratio_median_by_layer"]))
        ax.plot(
            layers, init_p2["ratio_median_by_layer"], color=COLORS["init"],
            linestyle=":", linewidth=1.3, label=LABELS["init"]
        )
    for m, data in arm_p2.items():
        vals = data["ratio_median_by_layer"]
        layers = np.arange(len(vals))
        st = STYLES[m]
        ax.plot(
            layers, vals, color=COLORS[m], label=LABELS[m],
            linestyle=st["linestyle"], linewidth=st["linewidth"],
            marker=st["marker"], markersize=st["markersize"],
            zorder=st["zorder"],
        )
    ax.set_title("(b) Final 1B Ratio by Layer (L0–L17)")
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Median ratio")
    ax.set_xticks(range(0, 18, 2))
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    # Panel C: Per-frequency-bucket bar chart
    ax = axes[2]
    buckets = ["rare", "medium", "frequent", "overall"]
    key_map = {
        "rare": "ratio_median_rare",
        "medium": "ratio_median_medium",
        "frequent": "ratio_median_frequent",
        "overall": "ratio_median",
    }
    series = []
    if init_p2:
        series.append(("init", init_p2))
    for m in ARM_ORDER:
        if m in arm_p2:
            series.append((m, arm_p2[m]))

    x = np.arange(len(buckets))
    width = 0.78 / len(series)
    for i, (name, data) in enumerate(series):
        vals = [data[key_map[b]] for b in buckets]
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax.bar(
            x + offset, vals, width=width * 0.92,
            color=COLORS[name], label=LABELS[name], alpha=0.9
        )
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + 0.001,
                f"{v:.3f}", ha="center", va="bottom", fontsize=7, rotation=90
            )
    ax.set_title("(c) Final 1B Ratio by Token Frequency")
    ax.set_xticks(x)
    ax.set_xticklabels(["Rare", "Medium", "Frequent", "Overall"])
    ax.set_ylabel("Median ratio")
    ax.set_ylim(0, max(d[key_map[b]] for _, d in series for b in buckets) * 1.28)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    out = FIG_DIR / "fig1_p2_mechanism.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvato {out}")


def plot_training_curves():
    train_curves = {}
    val_curves = {}
    seen_events = set()

    for m in ARM_ORDER:
        events = load_jsonl(metrics_path(m))
        if not events:
            continue
        t_pts, v_pts = [], []
        for e in events:
            ev = e.get("event", "")
            seen_events.add(ev)
            step = e.get("step")
            if step is None:
                continue
            if "val_loss" in e:
                v_pts.append((step, e["val_loss"]))
            elif ev in {"val", "eval", "validation"} and "loss" in e:
                v_pts.append((step, e["loss"]))
            elif "train_loss" in e:
                t_pts.append((step, e["train_loss"]))
            elif ev in {"train", "step", ""} and "loss" in e:
                t_pts.append((step, e["loss"]))
        if t_pts:
            train_curves[m] = sorted(t_pts)
        if v_pts:
            val_curves[m] = sorted(v_pts)

    if not train_curves and not val_curves:
        print(f"[SKIP] fig2_training_curves.png: nessun dato di loss trovato (eventi visti: {sorted(seen_events)}).")
        return

    has_diff = len(val_curves) >= 2
    n_panels = int(bool(train_curves)) + int(bool(val_curves)) + int(has_diff)
    fig, axes = plt.subplots(1, n_panels, figsize=(5.3 * n_panels, 4.2))
    if n_panels == 1:
        axes = [axes]

    idx = 0
    if train_curves:
        ax = axes[idx]
        idx += 1
        for m, pts in train_curves.items():
            xs, ys = zip(*pts)
            st = STYLES[m]
            ax.plot(
                xs, ys, color=COLORS[m], label=LABELS[m],
                linestyle=st["linestyle"],
                linewidth=1.7 if m == "eager" else 1.25,
                alpha=0.9, zorder=st["zorder"],
            )
        ax.set_title("(a) Training Loss (1B Runs)")
        ax.set_xlabel("Training step")
        ax.set_ylabel("Cross-Entropy (nat)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)

    if val_curves:
        ax = axes[idx]
        idx += 1
        for m, pts in val_curves.items():
            xs, ys = zip(*pts)
            st = STYLES[m]
            ax.plot(
                xs, ys, color=COLORS[m], label=LABELS[m],
                linestyle=st["linestyle"], linewidth=st["linewidth"],
                marker=st["marker"], markersize=st["markersize"],
                alpha=0.95, zorder=st["zorder"],
            )
        ax.set_title("(b) Validation Loss Trajectory")
        ax.set_xlabel("Training step")
        ax.set_ylabel("Validation Cross-Entropy (nat)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)

    if has_diff:
        ax = axes[idx]
        ax.axhspan(-0.005, 0.005, color="#E0E0E0", alpha=0.55, label="±0.005 practical band")
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.1)

        if "off" in val_curves:
            ref = dict(val_curves["off"])
            for m in ("eager", "lazy"):
                if m not in val_curves:
                    continue
                cur = dict(val_curves[m])
                steps = sorted(set(ref) & set(cur))
                diffs = [cur[s] - ref[s] for s in steps]
                st = STYLES[m]
                ax.plot(
                    steps, diffs, color=COLORS[m], label=f"{m} − off",
                    linestyle=st["linestyle"], linewidth=1.8,
                    marker=st["marker"], markersize=4.0, zorder=st["zorder"],
                )
            ax.set_title("(c) Validation Loss Difference vs off")
            ax.set_ylabel("Δ Validation CE (nat; negative = better)")
        else:
            ref = dict(val_curves["eager"])
            cur = dict(val_curves["lazy"])
            steps = sorted(set(ref) & set(cur))
            diffs = [cur[s] - ref[s] for s in steps]
            ax.plot(
                steps, diffs, color=COLORS["lazy"], label="lazy − eager",
                linestyle="-", linewidth=1.8, marker="o", markersize=4.0, zorder=4,
            )
            ax.set_title("(c) Validation Loss Difference (lazy − eager)")
            ax.set_ylabel("Δ Validation CE (nat; negative = lazy better)")

        ax.set_xlabel("Training step")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    out = FIG_DIR / "fig2_training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvato {out}")


def plot_bootstrap_deltas():
    files = sorted(MODAL_DIR.glob("bootstrap_*.json"))
    if not files:
        print("[SKIP] fig3_bootstrap_deltas.png: nessun file bootstrap_*.json trovato.")
        return

    buckets = ["rare", "medium", "frequent", "total"]
    bucket_labels = ["Rare\n(5,531)", "Medium\n(16,349)", "Frequent\n(240,264)", "Total\n(262,144)"]

    fig, axes = plt.subplots(1, len(files), figsize=(6.8 * len(files), 4.6), sharey=True)
    if len(files) == 1:
        axes = [axes]

    legend_handles = None
    for ax, fpath in zip(axes, files):
        data = load_json(fpath)
        res = data["results"]
        title = fpath.stem.replace("bootstrap_", "").replace("_vs_", " − ")

        y_pos = np.arange(len(buckets))
        deltas, lo_err, hi_err, probs = [], [], [], []
        for b in buckets:
            r = res[b]
            d = r["delta"]
            lo, hi = r["ci95"]
            deltas.append(d)
            lo_err.append(d - lo)
            hi_err.append(hi - d)
            probs.append(r["p_delta_lt_0"])

        h_band = ax.axvspan(-0.005, 0.005, color="#E0E0E0", alpha=0.6, label="±0.005 nat practical band")
        h_zero = ax.axvline(0.0, color="#333333", linestyle="--", linewidth=1.2, label="No difference (Δ = 0)")
        h_ci = ax.errorbar(
            deltas, y_pos, xerr=[lo_err, hi_err],
            fmt="o", color="#0072B2", ecolor="#0072B2",
            elinewidth=2.0, capsize=4, markersize=6, label="Point estimate & 95% CI",
        )
        if legend_handles is None:
            legend_handles = [h_ci, h_zero, h_band]

        x_min = min(d - e for d, e in zip(deltas, lo_err))
        x_max = max(d + e for d, e in zip(deltas, hi_err))
        span = max(x_max - x_min, 0.015)
        ax.set_xlim(x_min - 0.12 * span, x_max + 0.56 * span)

        for y, d, hi_e, p in zip(y_pos, deltas, hi_err, probs):
            ax.text(
                d + hi_e + 0.03 * span, y,
                f"Δ={d:+.4f}  P(<0)={p:.2f}",
                va="center", ha="left", fontsize=8.5,
            )

        ax.set_yticks(y_pos)
        ax.set_yticklabels(bucket_labels)
        ax.invert_yaxis()
        ax.set_xlabel("Δ Cross-Entropy (nat; negative = first model better)")
        ax.set_title(f"Paired Bootstrap (95% CI): {title}")
        ax.grid(axis="x", alpha=0.25)

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=3,
        frameon=False,
    )
    fig.tight_layout()
    out = FIG_DIR / "fig3_bootstrap_deltas.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvato {out}")


def plot_zeroshot():
    arms = {}
    for m in ARM_ORDER:
        d = load_json(MODAL_DIR / f"{m}_1b_zeroshot.json")
        if d is not None:
            arms[m] = d["results"]

    if not arms:
        print("[SKIP] fig4_zeroshot_benchmarks.png: nessun file *_1b_zeroshot.json trovato.")
        return

    tasks = ["hellaswag", "piqa", "arc_easy", "arc_challenge"]
    task_labels = ["HellaSwag", "PIQA", "ARC-Easy", "ARC-Challenge", "Macro Mean"]

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), sharey=True)
    metrics = [
        ("acc,none", "acc_stderr,none", "Zero-Shot Accuracy (acc)"),
        ("acc_norm,none", "acc_norm_stderr,none", "Zero-Shot Normalized Accuracy (acc_norm)"),
    ]

    x = np.arange(len(task_labels))
    width = 0.72 / len(arms)

    for ax, (m_key, se_key, title) in zip(axes, metrics):
        for i, (m, res) in enumerate(arms.items()):
            vals = [res[t][m_key] * 100.0 for t in tasks]
            ses = [res[t][se_key] * 100.0 for t in tasks]
            mean_v = float(np.mean(vals))
            mean_se = math.sqrt(sum(s * s for s in ses)) / len(ses)
            vals.append(mean_v)
            ses.append(mean_se)

            offset = (i - (len(arms) - 1) / 2) * width
            bars = ax.bar(
                x + offset, vals, width=width * 0.92, yerr=ses, capsize=3,
                color=COLORS[m], label=LABELS[m], alpha=0.9,
                error_kw={"elinewidth": 1.1, "ecolor": "#333333"},
            )
            for bar, v, se in zip(bars, vals, ses):
                ax.text(
                    bar.get_x() + bar.get_width() / 2, v + se + 0.8,
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5,
                )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 75)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    out = FIG_DIR / "fig4_zeroshot_benchmarks.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Salvato {out}")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_p2_mechanism()
    plot_training_curves()
    plot_bootstrap_deltas()
    plot_zeroshot()


if __name__ == "__main__":
    main()
