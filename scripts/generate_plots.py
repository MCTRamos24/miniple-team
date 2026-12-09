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


def _ema(values, span):
    """Exponential moving average (bias-corrected) used only for display."""
    alpha = 2.0 / (span + 1.0)
    out, acc, weight = [], 0.0, 0.0
    for v in values:
        acc = alpha * v + (1.0 - alpha) * acc
        weight = alpha + (1.0 - alpha) * weight
        out.append(acc / weight)
    return out


def _paired_diff(cur, ref):
    """Step-aligned difference cur - ref over the steps both arms logged."""
    ref_map, cur_map = dict(ref), dict(cur)
    steps = sorted(set(ref_map) & set(cur_map))
    return steps, [cur_map[s] - ref_map[s] for s in steps]


def plot_training_curves():
    """Fig. 2: absolute curves (top) and paired differences vs a reference arm (bottom).

    The three arms share data order and batch geometry, so per-step paired
    differences cancel batch-to-batch noise; the absolute curves alone hide
    differences of a few millinats behind curves spanning several nats.
    """
    train_curves, val_curves, val_end = {}, {}, {}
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
            elif ev == "diagnostic_validation" and "loss" in e:
                # Bounded-stop endpoint: same frozen 128x2048 full-vocabulary protocol.
                val_end[m] = (step, e["loss"])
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

    ref = "off" if "off" in val_curves or "off" in train_curves else "eager"
    others = [m for m in ARM_ORDER if m != ref]
    ema_span = 25  # logged points (one every 10 updates) -> ~250 updates

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))
    (ax_tr, ax_va), (ax_dtr, ax_dva) = axes

    def style_line(ax, m, xs, ys, markers=True, lw=None):
        st = STYLES[m]
        kw = dict(color=COLORS[m], label=LABELS[m], linestyle=st["linestyle"],
                  linewidth=lw or st["linewidth"], zorder=st["zorder"], alpha=0.95)
        if markers:
            kw.update(marker=st["marker"], markersize=st["markersize"])
        ax.plot(xs, ys, **kw)

    def add_inset(ax, curves, x_from):
        ins = ax.inset_axes([0.40, 0.40, 0.56, 0.52])
        lo, hi = math.inf, -math.inf
        for m, pts in curves.items():
            xs, ys = zip(*pts)
            sel = [(x, y) for x, y in zip(xs, ys) if x >= x_from]
            if not sel:
                continue
            sx, sy = zip(*sel)
            style_line(ins, m, sx, sy, lw=1.4)
            lo, hi = min(lo, *sy), max(hi, *sy)
        if lo < hi:
            pad = 0.08 * (hi - lo)
            ins.set_ylim(lo - pad, hi + pad)
        ins.tick_params(labelsize=7)
        ins.grid(alpha=0.25)
        ins.set_title(f"zoom: step ≥ {x_from}", fontsize=7.5)
        ax.indicate_inset_zoom(ins, edgecolor="#999999", alpha=0.6)

    # (a) absolute training loss (raw logged curves).
    if train_curves:
        for m, pts in train_curves.items():
            xs, ys = zip(*pts)
            style_line(ax_tr, m, xs, ys, markers=False, lw=1.2)
        # No zoom here: the arms differ by ~1e-3 nat, below the batch noise of the
        # raw curve; panel (c) shows the paired difference instead.
        ax_tr.legend(frameon=False, loc="upper right")
    ax_tr.set_title("(a) Training loss (sampled softmax; not frozen CE)")
    ax_tr.set_xlabel("Training step")
    ax_tr.set_ylabel("Cross-entropy (nat)")
    ax_tr.grid(alpha=0.25)

    # (b) absolute validation CE: scheduled points (+ bounded-stop endpoint) with zoom.
    if val_curves:
        full = {m: pts + ([val_end[m]] if m in val_end else []) for m, pts in val_curves.items()}
        for m, pts in full.items():
            xs, ys = zip(*pts)
            style_line(ax_va, m, xs, ys)
        add_inset(ax_va, full, 4000)
        ax_va.legend(frameon=False, loc="center", bbox_to_anchor=(0.55, 0.22))
    ax_va.set_title("(b) Validation CE (frozen 128×2048, full vocabulary)")
    ax_va.set_xlabel("Training step")
    ax_va.set_ylabel("Validation cross-entropy (nat)")
    ax_va.grid(alpha=0.25)

    def diff_axes(ax, title):
        ax.axhspan(-0.005, 0.005, color="#E0E0E0", alpha=0.55, label="±0.005 practical band")
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=1.1)
        ax.set_title(title)
        ax.set_xlabel("Training step")
        ax.set_ylabel(f"Δ CE vs {ref} (nat; negative = better)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, loc="upper left", fontsize=8)

    # (c) paired training-loss difference (same batches, EMA-smoothed for display).
    if ref in train_curves:
        for m in others:
            if m not in train_curves:
                continue
            steps, diffs = _paired_diff(train_curves[m], train_curves[ref])
            ax_dtr.plot(steps, diffs, color=COLORS[m], linewidth=0.6, alpha=0.25)
            ax_dtr.plot(steps, _ema(diffs, ema_span), color=COLORS[m],
                        linestyle=STYLES[m]["linestyle"], linewidth=1.8,
                        label=f"{m} − {ref} (EMA {ema_span} logs)", zorder=STYLES[m]["zorder"])
    diff_axes(ax_dtr, f"(c) Paired training-loss difference vs {ref}")
    ax_dtr.set_ylim(-0.01, 0.01)

    # (d) paired validation difference at each scheduled point and at the endpoint.
    if ref in val_curves:
        for m in others:
            if m not in val_curves:
                continue
            steps, diffs = _paired_diff(val_curves[m], val_curves[ref])
            st = STYLES[m]
            ax_dva.plot(steps, diffs, color=COLORS[m], label=f"{m} − {ref}",
                        linestyle=st["linestyle"], linewidth=1.8, marker=st["marker"],
                        markersize=4.0, zorder=st["zorder"])
            if m in val_end and ref in val_end and val_end[m][0] == val_end[ref][0]:
                ax_dva.plot([val_end[m][0]], [val_end[m][1] - val_end[ref][1]], marker="D",
                            markersize=6, markerfacecolor="white", markeredgecolor=COLORS[m],
                            markeredgewidth=1.6, linestyle="none", zorder=5)
        if val_end:
            ax_dva.plot([], [], marker="D", markerfacecolor="white", markeredgecolor="#333333",
                        linestyle="none", label="final step (bounded-stop eval)")
    diff_axes(ax_dva, f"(d) Validation CE difference vs {ref}")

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

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.5), sharey=True)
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
                    f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5,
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
