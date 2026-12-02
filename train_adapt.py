"""Continued pretraining of a MiniPLE checkpoint on Italian, with optional English replay (track F).

A NEW training stage: only the model weights of --init-weights are loaded (train.py's
load_initial_weights); the optimizer, step counter and learning-rate schedule start fresh. The
course recipe in train.py is not changed; this script reuses its loader, optimizer, schedule,
evaluation and checkpoint helpers.

Data (all verified before training):
  --ita-dir     a corpus from prepare_data_ita.py (train.bin for training, dev.bin for evaluation);
                file sha256 must match its metadata.json
  --replay-dir  a corpus from the course prepare_data.py; its stage1_l2.bin is the English replay
  --val-file    the frozen course English validation (sha256 checked)

Mixture: --replay r makes a fixed, deterministic share r of the micro-batches English (r = 1: English
only, for the re-warm check of the proposal). Micro-batch
k (counted from the start of the run) is English if floor((k+1)*r) > floor(k*r), so over any
prefix the English share is r up to one micro-batch, and runs with different r read the Italian
stream in the same order. Data is never repeated: the run stops before starting if a source is
too small for the scheduled tokens. --ita-start-token N starts reading the Italian train stream at
token N instead of 0 (noise pilot: a different slice of the same shuffled corpus).

Schedule: linear warmup (--warmup-tokens), constant peak, linear decay to zero over the last
--decay-fraction of the steps (train.wsd_lr). Full-vocabulary softmax for every step.

Automatic stops (a "stopped" event with the reason; latest.pt is not overwritten, no final.pt,
exit status 3):
  - non-finite gradient norm (from a non-finite loss or gradient);
  - non-finite Italian dev or English validation loss;
  - after warmup, Italian dev loss above its step-0 value for --stop-ita-evals consecutive
    evaluations (default 2; 0 disables, e.g. for English-only runs);
  - English validation loss more than --stop-eng-nats (default 3.0) above its step-0 value while the
    Italian dev loss is not lower than at the previous evaluation (divergence; large English
    forgetting alone never stops a run).

Clipped steps: every step whose gradient norm exceeds --grad-clip is counted on the device; train
events report the count since the previous event and the running total.

Snapshots: --snapshot-fractions 0.25,0.5,0.75 saves model-only checkpoints (weights and config,
loadable by the evaluation scripts) after those shares of the steps, as snapshot_stepNNNNN.pt.

Logs: metrics.jsonl (start / train / validation / snapshot / stopped / complete events). Validation reports the
full-vocabulary next-token CE on the first --eval-sequences x --eval-seq-len (default 2048) tokens of the Italian dev
set and of the frozen English validation, at step 0 and every --eval-interval steps.

Examples:
  # R2-like run on the GPU (10% English replay, 1B tokens)
  python train_adapt.py --init-weights baselines/50b/final_l3_mix.pt --ita-dir data/ita_v2 \
      --replay-dir data/eng_replay_v1 --replay 0.1 --total-tokens 1000000000 --out-dir runs/r2
  # resume after an interruption (same arguments plus --resume, without --init-weights)
  python train_adapt.py --resume runs/r2/latest.pt --ita-dir data/ita_v2 ... --out-dir runs/r2
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import torch

from model import MiniPLE, MiniPLEConfig
from train import (MemmapTokenLoader, autocast_context, choose_device, choose_dtype, evaluate,
                   load_initial_weights, log_metrics, make_optimizer, save_checkpoint, sha256_file,
                   wsd_lr)
from validation_reference import verify_validation_reference

ROOT = Path(__file__).resolve().parent
ITA_FORMAT = "miniple-ita-v1"
SCHEDULE_KIND = "italian-adaptation-v1"


class LanguageMixer:
    """Deterministic micro-batch language choice with an exact long-run English share."""

    def __init__(self, replay: float):
        if not 0 <= replay <= 1:
            raise ValueError("--replay must be in [0, 1]")
        self.share = Fraction(str(replay)).limit_denominator(10_000)
        self.index = 0

    def english_before(self, n: int) -> int:
        """How many of the first n micro-batches are English."""
        return math.floor(n * self.share)

    def next(self) -> str:
        k = self.index
        self.index += 1
        return "eng" if self.english_before(k + 1) > self.english_before(k) else "ita"

    def state_dict(self) -> dict[str, Any]:
        return {"index": self.index, "share": str(self.share)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state["share"] != str(self.share):
            raise ValueError(f"Resume replay mismatch: checkpoint={state['share']}, current={self.share}")
        self.index = int(state["index"])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ita-dir", type=Path, required=True)
    p.add_argument("--replay-dir", type=Path)
    p.add_argument("--replay", type=float, default=0.0, help="Share of English micro-batches, in [0, 1]")
    p.add_argument("--val-file", type=Path, default=ROOT / "baselines/validation/val_l2.bin")
    p.add_argument("--init-weights", type=Path, help="Pretrained checkpoint; only its model weights are loaded")
    p.add_argument("--resume", type=Path, help="latest.pt of this run, to continue after an interruption")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--ita-start-token", type=int, default=0,
                   help="First Italian train token to read (default 0); the slice must fit without repetition")

    p.add_argument("--total-tokens", type=int, required=True, help="Training tokens of the whole stage")
    p.add_argument("--decay-fraction", type=float, default=0.2, help="Share of steps for the final linear decay")
    p.add_argument("--warmup-tokens", type=int, default=10_000_000)
    p.add_argument("--lr", type=float, default=6e-4, help="AdamW peak LR (embeddings, norms, sinks)")
    p.add_argument("--muon-lr", type=float, default=8e-4, help="Muon peak LR (hidden matrices)")
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--micro-batch", type=int, default=20)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=2048)

    p.add_argument("--eval-interval", type=int, default=250, help="Optimizer steps between evaluations (0: start and end only)")
    p.add_argument("--eval-sequences", type=int, default=128)
    p.add_argument("--eval-batch", type=int, help="Sequences per evaluation batch (default: --micro-batch)")
    p.add_argument("--eval-seq-len", type=int, default=2048,
                   help="Evaluation sequence length; 2048 is the course protocol, keep it for comparable numbers")
    p.add_argument("--save-interval", type=int, default=500, help="Optimizer steps between latest.pt saves (0: off)")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--stop-after-steps", type=int,
                   help="Stop (and save latest.pt) after this many steps without changing the schedule; for tests")

    p.add_argument("--attn", choices=["auto", "flash", "sdpa"], default="auto")
    p.add_argument("--loss-backend", choices=["auto", "torch", "liger", "chunked"], default="auto")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--compile-mode", default="max-autotune-no-cudagraphs")
    p.add_argument("--grad-checkpointing", action="store_true")
    p.add_argument("--ce-chunk-size", type=int, default=2048)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--stop-ita-evals", type=int, default=2,
                   help="Stop after this many consecutive post-warmup evaluations with Italian dev loss above "
                        "its step-0 value (0: never)")
    p.add_argument("--stop-eng-nats", type=float, default=3.0,
                   help="Stop if English validation loss exceeds its step-0 value by this much while Italian dev "
                        "loss is not improving (0: never)")
    p.add_argument("--snapshot-fractions", default="",
                   help="Comma-separated shares of the steps after which to save a model-only snapshot, e.g. "
                        "0.25,0.5,0.75 (default: none)")
    p.add_argument("--train-only", choices=["all", "tables"], default="all",
                   help="'tables': train only the token-indexed tables (token embedding, also the tied "
                        "output layer, and the per-layer PLE embedding); everything else is frozen")
    args = p.parse_args(argv)

    if (args.init_weights is None) == (args.resume is None):
        p.error("give exactly one of --init-weights (new stage) or --resume (continue this run)")
    if args.replay > 0 and args.replay_dir is None:
        p.error("--replay > 0 needs --replay-dir")
    if not 0 < args.decay_fraction <= 1:
        p.error("--decay-fraction must be in (0, 1]")
    for name in ("total_tokens", "micro_batch", "grad_accum", "seq_len", "eval_sequences", "log_interval",
                 "ce_chunk_size", "warmup_tokens"):
        if getattr(args, name) <= 0:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if args.ita_start_token < 0 or args.stop_ita_evals < 0 or args.stop_eng_nats < 0:
        p.error("--ita-start-token, --stop-ita-evals and --stop-eng-nats must not be negative")
    try:
        args.snapshot_fractions = sorted({float(f) for f in args.snapshot_fractions.split(",") if f.strip()})
    except ValueError:
        p.error("--snapshot-fractions must be comma-separated numbers")
    if any(not 0 < f < 1 for f in args.snapshot_fractions):
        p.error("--snapshot-fractions must be in (0, 1)")
    if args.eval_batch is None:
        args.eval_batch = args.micro_batch
    return args


def load_italian(ita_dir: Path) -> dict[str, Any]:
    meta = json.loads((ita_dir / "metadata.json").read_text())
    if meta.get("format") != ITA_FORMAT or meta.get("vocab_size") != 32_768 or meta.get("dtype") != "uint16":
        raise ValueError(f"{ita_dir} is not a {ITA_FORMAT} corpus from prepare_data_ita.py")
    for split in ("train", "dev"):
        record = meta["splits"][split]
        path = ita_dir / record["file"]
        if path.stat().st_size != record["tokens"] * 2:
            raise ValueError(f"{path}: size does not match metadata")
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"{path}: sha256 does not match metadata; the frozen corpus was changed")
    return meta


def schedule_for(args, mixer: LanguageMixer, sources: dict[str, Any]) -> dict[str, Any]:
    tokens_per_step = args.micro_batch * args.seq_len * args.grad_accum
    total_steps = args.total_tokens // tokens_per_step
    decay_steps = max(1, round(total_steps * args.decay_fraction))
    stage1_steps = total_steps - decay_steps
    warmup_steps = max(1, math.ceil(args.warmup_tokens / tokens_per_step))
    if total_steps < 2 or warmup_steps >= stage1_steps:
        raise ValueError(f"Schedule too short: {total_steps} steps, warmup {warmup_steps}, "
                         f"stable phase ends at step {stage1_steps}")
    microbatches = total_steps * args.grad_accum
    eng_microbatches = mixer.english_before(microbatches)
    ita_microbatches = microbatches - eng_microbatches
    tokens_per_microbatch = args.micro_batch * args.seq_len
    start = {"ita": args.ita_start_token, "eng": 0}
    # Check only the data this invocation will read: a run stopped by --stop-after-steps (the
    # re-warm check) reads the first steps of the full schedule, not all of it. A later --resume
    # without the stop calls this again and checks the whole schedule.
    run_steps = total_steps if args.stop_after_steps is None else min(total_steps, args.stop_after_steps)
    run_eng = mixer.english_before(run_steps * args.grad_accum)
    run_ita = run_steps * args.grad_accum - run_eng
    needed = {"ita": run_ita * tokens_per_microbatch + 1,
              "eng": run_eng * tokens_per_microbatch + 1 if run_eng else 0}
    for lang, count in needed.items():
        available = (sources[lang]["tokens"] if lang in sources else 0) - start[lang]
        if count > max(available, 0):
            raise ValueError(f"{lang} source has {max(available, 0):,} tokens from token {start[lang]:,} but the "
                             f"schedule needs {count:,}; data is never repeated, so reduce --total-tokens, "
                             "move --ita-start-token or prepare more data")
    return {
        "kind": SCHEDULE_KIND,
        "micro_batch": args.micro_batch, "grad_accum": args.grad_accum, "seq_len": args.seq_len,
        "tokens_per_step": tokens_per_step, "total_steps": total_steps, "stage1_steps": stage1_steps,
        "decay_steps": decay_steps, "warmup_steps": warmup_steps,
        "total_scheduled_tokens": total_steps * tokens_per_step,
        "replay": str(mixer.share),
        "ita_start_token": args.ita_start_token,
        "ita_microbatches": ita_microbatches, "eng_microbatches": eng_microbatches,
        "ita_tokens": ita_microbatches * tokens_per_microbatch,
        "eng_tokens": eng_microbatches * tokens_per_microbatch,
        "lr": args.lr, "muon_lr": args.muon_lr, "muon_momentum": args.muon_momentum,
        "weight_decay": args.weight_decay, "beta1": args.beta1, "beta2": args.beta2,
        "grad_clip": args.grad_clip, "warmup_tokens": args.warmup_tokens,
        "decay_fraction": args.decay_fraction,
        "sources": {lang: {k: v for k, v in s.items() if k != "path"} for lang, s in sources.items()},
        "softmax": "full",
        "trainable": args.train_only,
    }


# Keys that must be equal when resuming (everything except lineage-only fields).
RESUME_KEYS = ("kind", "micro_batch", "grad_accum", "seq_len", "tokens_per_step", "total_steps",
               "stage1_steps", "decay_steps", "warmup_steps", "replay", "lr", "muon_lr", "muon_momentum",
               "weight_decay", "beta1", "beta2", "grad_clip", "sources", "dtype", "trainable",
               "ita_start_token")

# Token-indexed lookup tables of MiniPLE (58,720,256 of 146,496,016 parameters in the course model).
TABLE_PARAMETERS = ("token_embedding.weight", "ple_embedding.weight")


def make_stage_optimizer(model: MiniPLE, args, device):
    """The course MuonAdamW for full training; for --train-only tables, freeze everything else and use
    the same torch.optim.AdamW settings that MuonAdamW applies to these tables (lr, betas, eps 1e-8,
    no weight decay, fused on CUDA): MuonAdamW itself refuses an empty Muon group."""
    if args.train_only == "all":
        return make_optimizer(model, args, device)
    tables = []
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in TABLE_PARAMETERS)
        if name in TABLE_PARAMETERS:
            tables.append(parameter)
    if len(tables) != len(TABLE_PARAMETERS):
        raise ValueError(f"Model is missing a token table: expected {TABLE_PARAMETERS}")
    optimizer = torch.optim.AdamW(tables, lr=args.lr, betas=(args.beta1, args.beta2), eps=1e-8,
                                  weight_decay=0.0, fused=(device.type == "cuda"))
    optimizer.param_groups[0].update(initial_lr=args.lr, kind="adamw")
    print(f"optimizer adamw (tables only): {sum(p.numel() for p in tables):,} trainable parameters; "
          f"{sum(p.numel() for p in model.parameters() if not p.requires_grad):,} frozen; peak_lr={args.lr}")
    return optimizer


class StoppedRun(Exception):
    """An automatic stop rule fired; the run is recorded as stopped, not failed."""


def new_monitor() -> dict[str, Any]:
    return {"dev0": None, "val0": None, "previous_dev": None, "bad_ita_evals": 0}


def stop_reason(monitor: dict[str, Any], step: int, dev: float, val: float, warmup_steps: int,
                stop_ita_evals: int, stop_eng_nats: float) -> str | None:
    """Update the validation monitor with one evaluation and return why the run must stop, or None.
    Rules in the module docstring; step 0 only records the reference values."""
    if not (math.isfinite(dev) and math.isfinite(val)):
        return f"non-finite validation loss (Italian dev {dev}, English validation {val})"
    if monitor["dev0"] is None:
        monitor.update(dev0=dev, val0=val, previous_dev=dev)
        return None
    reason = None
    if step > warmup_steps:
        monitor["bad_ita_evals"] = monitor["bad_ita_evals"] + 1 if dev > monitor["dev0"] else 0
        if stop_ita_evals and monitor["bad_ita_evals"] >= stop_ita_evals:
            reason = (f"Italian dev loss {dev:.4f} above its step-0 value {monitor['dev0']:.4f} for "
                      f"{monitor['bad_ita_evals']} consecutive evaluations after warmup")
    if reason is None and stop_eng_nats and val > monitor["val0"] + stop_eng_nats and dev >= monitor["previous_dev"]:
        reason = (f"English validation loss {val:.4f} more than {stop_eng_nats} nats above its step-0 value "
                  f"{monitor['val0']:.4f} while Italian dev loss is not improving ({dev:.4f})")
    monitor["previous_dev"] = dev
    return reason


def main(argv=None):
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = (args.out_dir / "job.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"Another job is using {args.out_dir}")
    if args.resume is None and any((args.out_dir / n).exists() for n in ("metrics.jsonl", "latest.pt", "final.pt")):
        lock.close()
        raise SystemExit(f"{args.out_dir} already contains a run; use a new --out-dir or --resume")
    status = args.out_dir / "status"
    status.write_text("preparing\n")
    try:
        run(args)
    except StoppedRun as exc:
        raise SystemExit(3) from exc
    except BaseException as exc:
        status.write_text(f"failed ({type(exc).__name__})\n")
        raise
    finally:
        lock.close()


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    device = choose_device(args.device)
    dtype = choose_dtype(args.dtype, device)

    # Data checks before any model work.
    meta = load_italian(args.ita_dir)
    verify_validation_reference(args.val_file)
    sources = {
        "ita": {"path": args.ita_dir / "train.bin", "tokens": meta["splits"]["train"]["tokens"],
                "sha256": meta["splits"]["train"]["sha256"]},
        "dev": {"path": args.ita_dir / "dev.bin", "tokens": meta["splits"]["dev"]["tokens"],
                "sha256": meta["splits"]["dev"]["sha256"]},
        "val": {"path": args.val_file, "tokens": args.val_file.stat().st_size // 2,
                "sha256": sha256_file(args.val_file)},
    }
    if args.replay > 0:
        path = args.replay_dir / "stage1_l2.bin"
        course_meta = json.loads((args.replay_dir / "metadata.json").read_text())
        if course_meta.get("vocab_size") != 32_768 or path.stat().st_size // 2 != course_meta["files"]["stage1_l2.bin"]:
            raise ValueError(f"{args.replay_dir} is not a complete course prepare_data.py corpus")
        sources["eng"] = {"path": path, "tokens": path.stat().st_size // 2, "sha256": sha256_file(path)}
    mixer = LanguageMixer(args.replay)
    schedule = schedule_for(args, mixer, sources)
    schedule["dtype"] = str(dtype)

    # Model: architecture from the checkpoint, runtime options from the command line.
    ckpt = None
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        previous = ckpt.get("schedule") or {}
        mismatched = [k for k in RESUME_KEYS if previous.get(k) != schedule.get(k)]
        if previous.get("kind") != SCHEDULE_KIND or mismatched:
            raise ValueError(f"Resume mismatch with {args.resume}: {mismatched or ['not an adaptation checkpoint']}")
        source_config = ckpt["model_config"]
    else:
        source_config = torch.load(args.init_weights, map_location="cpu", weights_only=False)["model_config"]
    cfg = MiniPLEConfig.from_checkpoint(source_config)
    if args.seq_len > cfg.max_seq_len:
        raise ValueError(f"--seq-len exceeds the model context {cfg.max_seq_len}")
    cfg.attn_backend, cfg.loss_backend = args.attn, args.loss_backend
    cfg.gradient_checkpointing, cfg.ce_chunk_size = args.grad_checkpointing, args.ce_chunk_size
    raw_model = MiniPLE(cfg).to(device)
    if ckpt is None:
        schedule["init_weights"] = load_initial_weights(raw_model, args.init_weights)
    else:
        schedule["init_weights"] = ckpt["schedule"]["init_weights"]
    optimizer = make_stage_optimizer(raw_model, args, device)
    schedule["trainable_parameters"] = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    scaler = torch.amp.GradScaler(device.type, enabled=(device.type in {"cuda", "mps"} and dtype == torch.float16))

    loaders = {"ita": MemmapTokenLoader(sources["ita"]["path"], args.micro_batch, args.seq_len, device, args.seed + 10)}
    if "eng" in sources:
        loaders["eng"] = MemmapTokenLoader(sources["eng"]["path"], args.micro_batch, args.seq_len, device, args.seed + 20)
    if args.eval_seq_len > cfg.max_seq_len:
        raise ValueError(f"--eval-seq-len exceeds the model context {cfg.max_seq_len}")
    dev_loader = MemmapTokenLoader(sources["dev"]["path"], args.eval_batch, args.eval_seq_len, device, args.seed + 30)
    val_loader = MemmapTokenLoader(sources["val"]["path"], args.eval_batch, args.eval_seq_len, device, args.seed + 40)
    loaders["ita"].reset(args.ita_start_token)
    counters = {"ita_tokens": 0, "eng_tokens": 0, "clipped_steps": 0}
    monitor = new_monitor()

    start_step = 0
    if ckpt is not None:
        raw_model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        states = ckpt["loader_states"]
        for lang, loader in loaders.items():
            loader.load_state_dict(states[lang])
        mixer.load_state_dict(states["mixer"])
        counters = {"clipped_steps": 0, **states["counters"]}
        monitor = {**new_monitor(), **states.get("monitor", {})}
        torch.set_rng_state(ckpt["torch_rng"].cpu())
        np.random.set_state(ckpt["numpy_rng"])
        random.setstate(ckpt["python_rng"])
        start_step = int(ckpt["step"]) + 1
        del ckpt
        print(f"resumed from {args.resume} at step {start_step}", flush=True)

    model = torch.compile(raw_model, mode=args.compile_mode, dynamic=False) if args.compile else raw_model
    total_steps, tokens_per_step = schedule["total_steps"], schedule["tokens_per_step"]
    end_step = total_steps if args.stop_after_steps is None else min(total_steps, args.stop_after_steps)
    print(json.dumps({k: v for k, v in schedule.items() if k != "sources"}, indent=1), flush=True)

    def loader_states():
        return {**{lang: loader.state_dict() for lang, loader in loaders.items()},
                "mixer": mixer.state_dict(), "counters": dict(counters), "monitor": dict(monitor)}

    def validate(step: int):
        dev = evaluate(raw_model, dev_loader, args.eval_sequences, device, dtype)
        val = evaluate(raw_model, val_loader, args.eval_sequences, device, dtype)
        print(f"  step {step}: dev Italian loss {dev:.4f} | val English loss {val:.4f}", flush=True)
        log_metrics(args.out_dir, "validation", step=step, tokens=step * tokens_per_step,
                    ita_tokens=counters["ita_tokens"], eng_tokens=counters["eng_tokens"],
                    # JSON has no NaN: a non-finite loss is logged as null and stops the run below
                    dev_ita_loss=dev if math.isfinite(dev) else None,
                    val_eng_loss=val if math.isfinite(val) else None, sequences=args.eval_sequences,
                    seq_len=args.eval_seq_len, full_vocabulary=True)
        reason = stop_reason(monitor, step, dev, val, schedule["warmup_steps"], args.stop_ita_evals,
                             args.stop_eng_nats)
        if reason:
            stop(step, reason)

    def stop(step: int, reason: str):
        print(f"STOPPED at step {step}: {reason}", flush=True)
        (args.out_dir / "status").write_text(f"stopped at step {step}: {reason}\n")
        log_metrics(args.out_dir, "stopped", step=step, reason=reason, automatic=True,
                    clipped_steps=counters["clipped_steps"],
                    checkpoint=str(args.out_dir / "latest.pt") if (args.out_dir / "latest.pt").exists() else None)
        raise StoppedRun(reason)

    snapshot_steps = {max(1, round(f * total_steps)) for f in args.snapshot_fractions}

    def save_snapshot(done: int):
        path = args.out_dir / f"snapshot_step{done:05d}.pt"
        torch.save({"model": raw_model.state_dict(), "model_config": asdict(raw_model.cfg), "step": done,
                    "tokens": done * tokens_per_step, "ita_tokens": counters["ita_tokens"],
                    "eng_tokens": counters["eng_tokens"], "schedule": schedule}, path)
        log_metrics(args.out_dir, "snapshot", step=done, tokens=done * tokens_per_step,
                    ita_tokens=counters["ita_tokens"], eng_tokens=counters["eng_tokens"],
                    checkpoint=str(path), checkpoint_sha256=sha256_file(path))

    log_metrics(args.out_dir, "start", step=start_step, resume=str(args.resume) if args.resume else None,
                args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                model_config=asdict(cfg), schedule=schedule)
    (args.out_dir / "status").write_text("training\n")
    if start_step == 0:
        validate(0)

    raw_model.train()
    optimizer.zero_grad(set_to_none=True)

    def new_window():
        # Loss sums stay on the device; reading them every micro-batch would force a GPU sync.
        return {lang: [torch.zeros((), device=device), 0] for lang in ("ita", "eng")}

    window = new_window()
    window_start, window_tokens = time.perf_counter(), 0
    clipped = torch.zeros((), dtype=torch.long, device=device)  # clipped steps not yet added to counters
    window_clipped, window_steps = 0, 0

    def flush_clipped() -> int:
        nonlocal clipped
        count = int(clipped)
        counters["clipped_steps"] += count
        clipped = torch.zeros((), dtype=torch.long, device=device)
        return count

    for step in range(start_step, end_step):
        lr_factor = wsd_lr(step, total_steps, schedule["stage1_steps"], 1.0, schedule["warmup_steps"])
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lr_factor
        optimizer.record_diagnostics = (step + 1) % args.log_interval == 0 or step == start_step
        for _ in range(args.grad_accum):
            lang = mixer.next()
            loader = loaders[lang]
            before = loader.pos
            x, y = loader.next_batch()
            if loader.pos != before + args.micro_batch * args.seq_len:
                raise RuntimeError(f"{lang} data would repeat; the schedule check should have prevented this")
            with autocast_context(device, dtype):
                loss = model(x, y)
            window[lang][0] += loss.detach().float()
            window[lang][1] += 1
            counters[f"{lang}_tokens"] += args.micro_batch * args.seq_len
            scaler.scale(loss / args.grad_accum).backward()
        scaler.unscale_(optimizer)
        try:
            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip,
                                                       foreach=(device.type == "cuda"), error_if_nonfinite=True)
        except RuntimeError as exc:
            if "non-finite" not in str(exc):
                raise
            flush_clipped()
            stop(step, "non-finite gradient norm (non-finite training loss or gradient)")
        clipped += grad_norm > args.grad_clip
        window_steps += 1
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        window_tokens += tokens_per_step

        done = step + 1
        if done % args.log_interval == 0 or step == start_step or done == end_step:
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - window_start
            losses = {lang: (float(s) / n if n else None) for lang, (s, n) in window.items()}
            seen = sum(n for _, n in window.values())
            mean = sum(float(s) for s, _ in window.values()) / seen
            window_clipped = flush_clipped()
            print(f"step {done:6d}/{total_steps} | loss {mean:.4f} (ita {losses['ita'] or float('nan'):.4f}, "
                  f"eng {losses['eng'] or float('nan'):.4f}) | lr x{lr_factor:.3f} | grad {float(grad_norm):.2f} | "
                  f"{window_tokens / max(elapsed, 1e-9):,.0f} tok/s", flush=True)
            log_metrics(args.out_dir, "train", step=done, tokens=done * tokens_per_step,
                        ita_tokens=counters["ita_tokens"], eng_tokens=counters["eng_tokens"],
                        loss=mean, ita_loss=losses["ita"], eng_loss=losses["eng"],
                        lr_factor=lr_factor, adamw_lr=args.lr * lr_factor, muon_lr=args.muon_lr * lr_factor,
                        grad_norm=float(grad_norm), tokens_per_second=window_tokens / max(elapsed, 1e-9),
                        clipped_steps_window=window_clipped, steps_window=window_steps,
                        clipped_steps_total=counters["clipped_steps"],
                        **(optimizer.diagnostics() if hasattr(optimizer, "diagnostics") else {}))
            window = new_window()
            window_start, window_tokens = time.perf_counter(), 0
            window_steps = 0

        if done in snapshot_steps:
            save_snapshot(done)
        if (args.eval_interval > 0 and done % args.eval_interval == 0) or done == total_steps:
            validate(done)
        if (args.save_interval > 0 and done % args.save_interval == 0) or (done == end_step and done < total_steps):
            flush_clipped()
            save_checkpoint(args.out_dir / "latest.pt", raw_model, optimizer, step, loader_states(),
                            args, schedule, scaler)

    if end_step < total_steps:
        (args.out_dir / "status").write_text(f"stopped at step {end_step} (--stop-after-steps)\n")
        log_metrics(args.out_dir, "stopped", step=end_step, checkpoint=str(args.out_dir / "latest.pt"))
        return
    flush_clipped()
    final = args.out_dir / "final.pt"
    save_checkpoint(final, raw_model, optimizer, total_steps - 1, loader_states(), args, schedule, scaler)
    digest = sha256_file(final)
    print(f"saved {final} (sha256 {digest})", flush=True)
    log_metrics(args.out_dir, "complete", step=total_steps, tokens=total_steps * tokens_per_step,
                ita_tokens=counters["ita_tokens"], eng_tokens=counters["eng_tokens"],
                clipped_steps=counters["clipped_steps"], checkpoint=str(final), checkpoint_sha256=digest)
    (args.out_dir / "status").write_text("complete\n")


if __name__ == "__main__":
    main()
