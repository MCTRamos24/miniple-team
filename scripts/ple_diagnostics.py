"""Offline static-vs-contextual PLE norm diagnostics (CPU, weights only).

Source is either a trusted MiniPLE checkpoint (--checkpoint PATH) or a freshly
initialised, untrained model (--fresh-init [--seed N], default seed 1337) built in
train.py's order: torch.manual_seed(seed), then MiniPLE(cfg) on CPU. --fresh-init
never loads a checkpoint; its report is the step-0 reference for a trained one.

--count-tokens DATA_DIR --out counts.npy writes the per-token-id count (int64, shape
(vocab,)) of the training input tokens a run consumes, for --token-counts. The loaders
read each training file sequentially from position 0, so a run consumes the prefix of
each file given by decay_required_tokens in its start event (--metrics, default the
supplied baseline run). --whole-files counts every token of those same files instead.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import MiniPLE, MiniPLEConfig
from ple_decay import ple_component_stats


def build_fresh_model(seed, cfg=None):
    """Seed, then construct on CPU, exactly as train.py does before any training step."""
    torch.manual_seed(seed)
    cfg = MiniPLEConfig() if cfg is None else cfg
    model_config = asdict(cfg)  # recorded before the inert overrides below
    cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "sdpa", "chunked", False  # never run forward
    return MiniPLE(cfg), model_config


DEFAULT_METRICS = Path(__file__).resolve().parents[1] / "baselines/3b/metrics.jsonl"
CHUNK_TOKENS = 1 << 24  # bincount widens to int64: 128 MiB per chunk


def consumed_prefixes(metrics: Path) -> dict[str, int]:
    """Tokens consumed per training file: decay_required_tokens of the run's start event(s)."""
    starts = [json.loads(line) for line in metrics.read_text().splitlines() if '"start"' in line]
    prefixes = [e["schedule"]["decay_required_tokens"] for e in starts if e.get("event") == "start"]
    if not prefixes:
        raise ValueError(f"no start event in {metrics}")
    if any(p != prefixes[0] for p in prefixes):
        raise ValueError(f"start events in {metrics} disagree on decay_required_tokens")
    return {name: int(n) for name, n in prefixes[0].items()}


def count_tokens(data_dir: Path, out: Path, metrics: Path, whole_files: bool) -> dict:
    """Count per token id over the training files and save an int64 (vocab,) .npy."""
    meta = json.loads((data_dir / "metadata.json").read_text())
    vocab = int(meta["vocab_size"])
    prefixes = consumed_prefixes(metrics)
    counts = np.zeros(vocab, dtype=np.int64)
    per_file = {}
    for name, prefix in prefixes.items():
        path = data_dir / name
        size = path.stat().st_size // 2
        if not whole_files and size < prefix + 1:  # the trainer also needs the final next-token label
            raise ValueError(f"{path} has {size:,} tokens; the run consumes {prefix:,} plus one label")
        n = size if whole_files else prefix
        tokens = np.memmap(path, dtype=np.uint16, mode="r", shape=(size,))
        for start in range(0, n, CHUNK_TOKENS):
            chunk = np.bincount(tokens[start:min(n, start + CHUNK_TOKENS)], minlength=vocab)
            if chunk.shape[0] != vocab:
                raise ValueError(f"{path} contains token ids >= vocab_size {vocab}")
            counts += chunk
        per_file[name] = n
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, counts)
    return {"data_dir": str(data_dir), "mode": "whole_files" if whole_files else "consumed",
            "metrics": str(metrics), "vocab_size": vocab,
            "files": per_file, "total_tokens": int(counts.sum()),
            "unseen_tokens": int((counts == 0).sum()), "out": str(out)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--fresh-init", action="store_true",
                        help="diagnose an untrained model built in train.py's seed-then-construct order")
    source.add_argument("--count-tokens", type=Path, metavar="DATA_DIR",
                        help="write per-token-id training input counts (.npy) to --out")
    parser.add_argument("--seed", type=int, default=None, help="--fresh-init seed (default 1337)")
    parser.add_argument("--token-counts", type=Path, default=None,
                        help=".npy integer array of shape (vocab,): training-stream count per token id")
    parser.add_argument("--out", type=Path, default=None, help="write JSON here instead of stdout")
    parser.add_argument("--metrics", type=Path, default=None,
                        help=f"--count-tokens: metrics.jsonl whose start event gives the consumed prefixes "
                             f"(default {DEFAULT_METRICS})")
    parser.add_argument("--whole-files", action="store_true",
                        help="--count-tokens: count whole training files, not only the consumed prefixes")
    args = parser.parse_args(argv)
    if args.seed is not None and not args.fresh_init:
        parser.error("--seed is only valid with --fresh-init")
    if args.count_tokens is None and (args.metrics is not None or args.whole_files):
        parser.error("--metrics and --whole-files are only valid with --count-tokens")
    if args.count_tokens is not None:
        if args.out is None or args.token_counts is not None:
            parser.error("--count-tokens needs --out and does not take --token-counts")
        summary = count_tokens(args.count_tokens, args.out, args.metrics or DEFAULT_METRICS, args.whole_files)
        print(json.dumps(summary, indent=2))
        return

    if args.fresh_init:
        seed = 1337 if args.seed is None else args.seed
        model, model_config = build_fresh_model(seed)
        cfg = model.cfg  # the token-counts check below needs cfg.vocab_size
        report = {"checkpoint": None, "init": "fresh", "seed": seed, "model_config": model_config}
    else:
        # Only load instructor or self-produced checkpoints: full training states use pickle.
        state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        cfg = MiniPLEConfig.from_checkpoint(state["model_config"])
        cfg.attn_backend, cfg.loss_backend, cfg.gradient_checkpointing = "sdpa", "chunked", False  # never run forward
        model = MiniPLE(cfg)
        model.load_state_dict(state["model"], strict=True)
        report = {"checkpoint": str(args.checkpoint)}
        if "step" in state:
            report["step"] = state["step"]  # as stored by save_checkpoint (evaluate_loss reports step + 1)
        report["model_config"] = state["model_config"]

    counts = None
    if args.token_counts is not None:
        array = np.load(args.token_counts)
        if array.ndim != 1 or array.shape[0] != cfg.vocab_size or array.dtype.kind not in "iu":
            raise ValueError(f"token counts must be an integer array of shape ({cfg.vocab_size},), "
                             f"got {array.dtype} {array.shape}")
        counts = torch.from_numpy(array.astype(np.int64))

    report.update(ple_component_stats(model, counts))
    write_report(report, args.out)


def write_report(report, out):
    text = json.dumps(report, indent=2) + "\n"
    if out is None:
        print(text, end="")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)


if __name__ == "__main__":
    main()
