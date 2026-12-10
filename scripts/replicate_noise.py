"""Run-to-run noise from the two independent `off` runs that share one configuration.

The 1B off run (analysis/modal_1b) and the 600M off run (analysis/modal_600m_wd005) use the same
trainer sources, seed 1337, data order, batch geometry and 3B LR schedule; PLE decay is inactive in
both (the 600M command passes --ple-weight-decay 0.05, which off ignores). Up to update 3500 they are
therefore replicates of one configuration, so their difference in the in-training validation CE
(BF16, same 128 x 2048 frozen targets, every 250 updates) measures run-to-run variation
(GPU non-determinism plus the recorded hardware difference) without any treatment.

This is NOT a seed-variance estimate: both runs share the initial weights. It is one replicate pair.
Arm differences at the same updates are listed next to it for comparison.

Usage: python3 scripts/replicate_noise.py --out analysis/modal_600m_wd005/off_replicate_noise.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def validation(path: Path) -> dict[int, float]:
    out = {}
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("event") == "validation":
            out[int(rec["step"])] = float(rec["loss"])
    return out


def gpu_name(config_path: Path) -> str | None:
    for line in json.loads(config_path.read_text()).get("gpu", "").splitlines():
        if "NVIDIA A" in line and "|" in line:
            return line.split("|")[1].split("NVIDIA", 1)[1].split("On")[0].strip()
    return None


def summary(values: np.ndarray) -> dict:
    return {"n": int(values.size), "mean": float(values.mean()), "sd": float(values.std(ddof=1)),
            "max_abs": float(np.abs(values).max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir-1b", type=Path, default=Path("analysis/modal_1b"))
    parser.add_argument("--dir-600m", type=Path, default=Path("analysis/modal_600m_wd005"))
    parser.add_argument("--late-from", type=int, default=2000, help="first update of the 'late' summary")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    c1 = json.loads((args.dir_1b / "off_training_config.json").read_text())
    c6 = json.loads((args.dir_600m / "off_training_config.json").read_text())
    if c1["source_sha256"] != c6["source_sha256"]:
        raise SystemExit("off runs have different trainer sources: not replicates")
    cmd_diff = sorted(set(c1["command"]) ^ set(c6["command"]))

    runs = {f"{m}_1b": validation(args.dir_1b / f"metrics_{m}_1b.jsonl") for m in ("off", "eager", "lazy")}
    runs.update({f"{m}_600m": validation(args.dir_600m / f"metrics_{m}_600m.jsonl") for m in ("off", "eager", "lazy")})
    steps = sorted(set(runs["off_1b"]) & set(runs["off_600m"]))
    rows = []
    for s in steps:
        o1 = runs["off_1b"][s]
        rows.append({
            "update": s,
            "off_600m_minus_off_1b": runs["off_600m"][s] - o1,
            "eager_1b_minus_off_1b": runs["eager_1b"][s] - o1,
            "lazy_1b_minus_off_1b": runs["lazy_1b"][s] - o1,
            "eager_600m_minus_off_600m": runs["eager_600m"][s] - runs["off_600m"][s],
            "lazy_600m_minus_off_600m": runs["lazy_600m"][s] - runs["off_600m"][s],
        })
    rep = np.array([r["off_600m_minus_off_1b"] for r in rows])
    late = np.array([r["off_600m_minus_off_1b"] for r in rows if r["update"] >= args.late_from])
    out = {
        "definition": "in-training validation CE (BF16, 128 x 2048 frozen targets); off_600m - off_1b at common updates",
        "scope": "one replicate pair, same seed and initial weights; not seed variance",
        "command_differences": cmd_diff,
        "gpus": {f"{m}_{s}": gpu_name(d / f"{m}_training_config.json")
                 for s, d in (("1b", args.dir_1b), ("600m", args.dir_600m)) for m in ("off", "eager", "lazy")},
        "replicate_all": summary(rep),
        f"replicate_from_{args.late_from}": summary(late),
        "per_update": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("gpus:", out["gpus"])
    for key in ("replicate_all", f"replicate_from_{args.late_from}"):
        s = out[key]
        print(f"{key}: n={s['n']} mean {s['mean']:+.5f} sd {s['sd']:.5f} max|d| {s['max_abs']:.5f}")


if __name__ == "__main__":
    main()
