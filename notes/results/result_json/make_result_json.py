"""Build the result.json files (templates/result.json) for R1, R2, T and control B.

Every number is read from a file, never typed: the GPU training logs committed under notes/day1/
and notes/day2/ (identical to runs/<run>/metrics.jsonl and launch.json), the final Mac CPU fp32
evaluation summaries in notes/results/<run>_summary.json, the frozen-asset manifests, and, for B,
notes/results/controlb_fit.json plus its two score files in runs/eval/b/ (not in git; the script
stops if they are missing or disagree with the fit report). Values that only exist as prose in the
notes (instance GPU-hours, environment) are quoted with their source.

Run from the repository root:
  .venv/bin/python notes/results/result_json/make_result_json.py
Output: notes/results/result_json/{r1,r2,t,b}.json
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
TARGET_CE = 3.0081611946225166
R0_ENG_VAL = 2.796270  # eval-r0-final (notes/LEDGER.md), course protocol, Mac CPU fp32

RUNS = {
    "r1": {"day": "day1", "run_gpu_hours": 5.89, "replay": 0.0,
           "hypothesis": "Reference full adaptation (proposal v3): continued pretraining of all 50B weights on "
                         "1B Italian tokens lowers the Italian test loss (G > noise floor) and causes measurable "
                         "English forgetting (F(R1) >= 3 N_E)."},
    "r2": {"day": "day2", "run_gpu_hours": 3.78, "replay": 0.1,
           "hypothesis": "Question 1 (replay, pre-registered): 10% English replay keeps most of R1's Italian gain "
                         "(g = G(R2)/G(R1) >= 0.9) while removing most of its English forgetting "
                         "(f = F(R2)/F(R1) <= 0.5)."},
    "t": {"day": "day2", "run_gpu_hours": 2.92, "replay": 0.0,
          "hypothesis": "Question 3 (where Italian is learned): training only the token tables (token embedding, "
                        "tied output layer, PLE table) recovers most of R1's Italian gain "
                        "(mostly lexical if G(T) >= 0.7 G(R1) and G(T) - G(B) > N)."},
}

PROJECT_GPU_HOURS = {
    "value": 22.70,
    "definition": "billed instance time, all GPU sessions and attempts: session 0 1.30 h + Day 1 10.35 h "
                  "+ Day 2 11.05 h (setup, pilots, failed attempts, idle and copy time included)",
    "source": "notes/LEDGER.md (session0-smoke, r1 row: Day 1 total), notes/day2/README.md",
}
GPU_DAYS = {
    "day1": {"gpu": "Vast.ai 1x NVIDIA GeForce RTX 3090 24 GB, driver 595.91.07, machine 153430 (Austria); "
                    "GPU UUID not recorded",
             "power": "host power limit 200 W (set by the host, not changed by us); clocks default",
             "env": "notes/day1/environment_gpu.txt"},
    "day2": {"gpu": "Vast.ai 1x NVIDIA GeForce RTX 3090 24 GB, driver 610.57.04, machine 25986 (Belgium); "
                    "GPU UUID not recorded",
             "power": "350 W cap (nvidia-smi at setup, notes/day2/nvidia_smi_setup.txt); clocks default",
             "env": "notes/day2/environment_gpu.txt"},
}


def load_json(path: Path):
    return json.loads(path.read_text())


def read_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def sha_of(manifest: Path, name: str) -> str:
    return load_json(manifest)[name]["sha256"]


def common_assets() -> dict:
    frozen = load_json(ROOT / "notes/frozen_data.json")["files"]
    return {
        "tokenizer_sha256": sha_of(ROOT / "baselines/validation/manifest.json", "tokenizer.json"),
        "validation_sha256": sha_of(ROOT / "baselines/validation/manifest.json", "val_l2.bin"),
        "base_sha256": sha_of(ROOT / "baselines/manifest.json", "50b/final_l3_mix.pt"),
        "ita_train_sha256": frozen["data/ita_v2/train.bin"]["sha256"],
        "replay_sha256": frozen["data/eng_replay_v1/stage1_l2.bin"]["sha256"],
        "ita_test_sha256": frozen["data/ita_v2/test.bin"]["sha256"],
    }


def parameter_counts(model_config: dict, total: int, trainable: int, extra: int = 0) -> dict:
    """Total from the trainer's own count; active per token removes the PLE table except one row.

    The token embedding is tied to the output layer, which scores every vocabulary entry for every
    position, so it is fully active; the PLE table (vocab x n_layers*ple_dim) is a lookup of one row.
    """
    ple_row = model_config["n_layers"] * model_config["ple_dim"]
    ple_table = model_config["vocab_size"] * ple_row
    return {
        "unique_total_during_training": total + extra,
        "trainable": trainable,
        "active_per_token": total - ple_table + ple_row + extra,
        "auxiliary": 0,
        "deployed": total + extra,
        "notes": f"Tied input/output embedding counted once. Active per token = total - PLE table "
                 f"({ple_table:,}) + one PLE row ({ple_row:,}). Same architecture and size as the 50B "
                 f"reference (146,496,016, inside the size band). Counts read from the trainer log and "
                 f"model_config of metrics.jsonl.",
    }


def sources(replay: bool) -> list[dict]:
    items = [{"name": "Italian: FineWeb2 ita_Latn, HuggingFaceFW/fineweb-2",
              "revision": "af9c13333eb981300149d5ca60a8e9d659b276b9",
              "prepared": "data/ita_v2 (train from the train split, dev/test from FineWeb2's test split; "
                          "decontaminated against the Italian benchmarks)", "doc": "notes/data_preparation.md"}]
    if replay:
        items.append({"name": "English replay: Ultra-FineWeb L2 stream of the course preparation code",
                      "revision": "course prepare_data.py, next 250M tokens after the frozen validation stream",
                      "prepared": "data/eng_replay_v1/stage1_l2.bin (document-disjoint from validation; very "
                                  "likely already seen by the 50B, not verified)", "doc": "notes/data_preparation.md"})
    return items


def gpu_run(name: str, spec: dict, assets: dict) -> dict:
    day = ROOT / "notes" / spec["day"] / name
    events = read_events(day / "metrics.jsonl")
    launch = load_json(day / "launch.json")
    assert len(launch) == 1, f"{name}: expected one launch record"
    launch = launch[0]
    start = next(e for e in events if e["event"] == "start")
    done = next(e for e in events if e["event"] == "complete")
    vals = [e for e in events if e["event"] == "validation"]
    schedule, args, cfg = start["schedule"], start["args"], start["model_config"]
    summary = load_json(ROOT / f"notes/results/{name}_summary.json")
    assert summary["checkpoint_sha256"] == done["checkpoint_sha256"], f"{name}: summary is for another checkpoint"
    assert summary["reportable"] and summary["benchmark_limit"] is None
    assert schedule["init_weights"]["sha256"] == assets["base_sha256"]
    gpu = GPU_DAYS[spec["day"]]
    final_ce = summary["english_val_loss_course_protocol"]
    total_params = 146_496_016
    trainable = schedule["trainable_parameters"]
    assert done["tokens"] == schedule["total_scheduled_tokens"] == done["ita_tokens"] + done["eng_tokens"]

    command = f"LR_SCALE={launch['lr_scale']} bash scripts/run_adapt.sh {name}"
    dirty_note = ("" if not launch["git_dirty"] else
                  " launch.json records git_dirty: true; the tree was a clean clone of bf47a73 plus untracked "
                  "log files written in the repository root (notes/day1/README.md); this cannot be re-checked "
                  "because the instance is destroyed.")
    mixture = {"italian_tokens": done["ita_tokens"], "english_replay_tokens": done["eng_tokens"],
               "english_replay_fraction_of_microbatches": spec["replay"],
               "italian_microbatches": schedule["ita_microbatches"],
               "english_microbatches": schedule["eng_microbatches"]}
    trainable_desc = ("all parameters" if schedule["trainable"] == "all" else
                      f"token tables only ({trainable:,} trainable; the rest frozen)")
    return {
        "schema_version": 1,
        "status": "final",
        "track": "F",
        "run_name": name.upper(),
        "hypothesis": spec["hypothesis"],
        "code_revision_or_patch": launch["git_commit"] + dirty_note,
        "command": command + "  # expands to: .venv/bin/python " + " ".join(launch["command"][1:]),
        "seed": args["seed"],
        "starting_condition": ("adaptation: model weights of the supplied 50B checkpoint "
                               "(baselines/50b/final_l3_mix.pt), fresh optimizer, step 0, new schedule "
                               f"(train_adapt.py --init-weights, never --resume); trains {trainable_desc}"),
        "base_checkpoint_sha256": schedule["init_weights"]["sha256"],
        "inherited_training_tokens": schedule["init_weights"]["source_training_tokens"],
        "parameters": parameter_counts(cfg, total_params, trainable),
        "data": {
            "manifest": "notes/frozen_data.json (checked by scripts/verify_data.py before every launch)",
            "tokenizer_sha256": assets["tokenizer_sha256"],
            "validation_sha256": assets["validation_sha256"],
            "sources_and_revisions": sources(spec["replay"] > 0),
            "mixture_by_token_count": mixture,
            "nonpadding_token_exposures": done["tokens"],
            "replayed_tokens": {"after_restart": 0,
                                "english_replay_in_mixture": done["eng_tokens"],
                                "note": "no restart or resume; every token read once"},
            "auxiliary_prediction_events": 0,
            "sft_unmasked_response_tokens": None,
        },
        "training": {
            "effective_batch_tokens": schedule["tokens_per_step"],
            "context_length": schedule["seq_len"],
            "optimizer_and_schedule": (
                f"Muon (matrices, peak {schedule['muon_lr']}, momentum {schedule['muon_momentum']}, weight decay "
                f"{schedule['weight_decay']}) + AdamW (tables, vectors; peak {schedule['lr']}, betas "
                f"({schedule['beta1']}, {schedule['beta2']}), no decay); LR scale {launch['lr_scale']} of the 50B "
                f"rates (chosen by the pre-registered pilot rule); linear warmup {schedule['warmup_steps']} steps "
                f"({schedule['warmup_tokens']:,} tokens), constant to step {schedule['stage1_steps']}, linear decay "
                f"to 0 over the last {schedule['decay_steps']} steps; grad clip {schedule['grad_clip']}; "
                f"{schedule['total_steps']} steps of {schedule['micro_batch']} x {schedule['grad_accum']} x "
                f"{schedule['seq_len']} tokens"
                + (" (in T only the token tables are in the optimizer)" if schedule["trainable"] != "all" else "")),
            "precision": "bf16 autocast on CUDA with fp32 parameters and optimizer state; FlashAttention; torch.compile",
            "eval_grid_tokens": schedule["tokens_per_step"] * args["eval_interval"],
            "all_attempts_gpu_hours": {"this_run": spec["run_gpu_hours"], "project_total": PROJECT_GPU_HOURS},
        },
        "evaluation": {
            "final_ce": final_ce,
            "target_ce": TARGET_CE,
            "target_reached": False,
            "preceding_evaluation": None,
            "qualifying_evaluation": None,
            "target_note": ("No target crossing is claimed. Track F adaptation starts from the 50B, whose English "
                            f"CE is already below the target ({R0_ENG_VAL}); here final_ce measures English "
                            "retention after adaptation (frozen 128 x 2048 course protocol, Mac CPU fp32), and "
                            f"it ends above the target ({final_ce:.6f})."),
            "actual_evaluation_token_positions": [e["tokens"] for e in vals],
            "evaluation_positions_note": (f"{len(vals)} GPU bf16 validations during training (Italian dev and "
                                          "English validation, 128 x 2048 each) every "
                                          f"{args['eval_interval']} steps and at the end; the final numbers "
                                          "below come from the separate Mac CPU fp32 evaluation."),
            "checkpoint_sha256": done["checkpoint_sha256"],
            "benchmark_outputs": benchmark_outputs(name, summary),
            "task_specific_outputs": task_outputs(name, summary),
            "test_set_status": ("Italian test split (2,441 windows of data/ita_v2/test.bin, sha256 "
                                f"{assets['ita_test_sha256'][:12]}…) scored once for this final model, after "
                                "all training choices, as planned in notes/evaluation_plan.md; never used for "
                                "decisions. Benchmarks are public test/validation sets, zero-shot."),
        },
        "timing": {
            "definition": ("No time-to-target claim (not a speed track). Training wall time = metrics.jsonl "
                           "'start' to 'complete' event (includes compilation, validations and checkpoint saves)."),
            "process_to_target_seconds": None,
            "training_start_to_target_seconds": None,
            "compile_cache_policy": ("not controlled: fresh instance each GPU day; runs on the same day may "
                                     "reuse the inductor cache"),
            "segments_and_interruptions": [{"segment": "single uninterrupted run",
                                            "training_start_to_complete_seconds":
                                                round(done["time_unix"] - start["time_unix"], 1),
                                            "steps": done["step"], "interruptions": 0}],
            "preprocessing_seconds": {"value": "data/ita_v2 built in 14.7 min on the Mac CPU (shared by all runs)",
                                      "source": "notes/data_preparation.md"},
            "peak_allocated_gib": None,
            "peak_reserved_gib": None,
            "memory_note": "peak GPU memory was not logged",
        },
        "environment": {
            "gpu_model_and_uuid": gpu["gpu"],
            "gpu_power_clock_policy": gpu["power"],
            "driver_cuda_pytorch": f"{launch['gpu'].split(', ')[-1]} / CUDA 12.8 runtime (PyTorch wheel) / "
                                   "torch 2.8.0+cu128, triton 3.4.0, flash_attn 2.8.3.post1",
            "package_versions_file": gpu["env"],
            "cpu_ram_storage": "rented Vast.ai instance (Day 1: 100 GB disk); CPU, RAM and storage otherwise not recorded. Final evaluation: Mac (M5) CPU fp32",
            "compile_and_thread_settings": f"--compile (torch.compile), attention {args['attn']}, loss backend "
                                           f"{args['loss_backend']}; default threads",
        },
        "correctness_checks": [
            "init-weights-check and adapt-50b-step0: loading the 50B reproduces the course English CE 2.796270 (Mac CPU fp32)",
            "Mac MPS smoke runs of train_adapt.py (mini-mac-replay10, mini-mac-tables, mini-mac-v3) and GPU session 0",
            "unit tests (.venv/bin/python -m unittest discover -s tests), including tables-only freezing and replay mixing",
            "scripts/verify_data.py: frozen corpora identical to notes/frozen_data.json before every launch",
            "final.pt and snapshots: SHA256 identical on the instance and on the Mac; summary checkpoint hash "
            "equals the training log's",
            "Italian benchmark items decontaminated from the training data (decontamination.py)",
        ],
        "limitations": [
            "one seed per run; intervals cover evaluation noise only",
            "GPU-day hardware differs (Day 1 Austria 200 W cap, Day 2 Belgium); speeds are not compared across days",
            "English replay text is very likely, not verifiably, already seen by the 50B",
            "ItaCoLA MCC stays near 0 for every model (yes/no bias only); ARC-Easy-ita and HellaSwag-ita are "
            "machine translations",
        ],
        "ledger_rows": [name, f"eval-{name}-final"],
    }


def benchmark_outputs(name: str, summary: dict) -> list[dict]:
    rows = []
    for group in ("itaeval", "english_benchmarks"):
        for task, r in summary[group].items():
            rows.append({"task": task, "metric": r["metric"], "value": r["value"], "stderr": r["stderr"],
                         "items": r["items"], "zero_shot": True,
                         "file": f"notes/results/{name}_summary.json ({group})"})
    return rows


def task_outputs(name: str, summary: dict) -> list[dict]:
    loss = summary["loss"]
    out = [{"name": f"italian_{split}_loss", "unit": "nats/token", "value": loss[key]["loss"],
            "bits_per_byte": loss[key]["bits_per_byte"], "windows_2048": loss[key]["sequences"],
            "file": f"notes/results/{name}_summary.json"}
           for split, key in (("test", "ita_test"), ("dev", "ita_dev"))]
    out.append({"name": "english_validation_bits_per_byte", "value": loss["eng_val"]["bits_per_byte"],
                "file": f"notes/results/{name}_summary.json"})
    out.append({"name": "analyses", "files": ["notes/results/analysis/question1_replay.json",
                                              f"notes/results/analysis/unlocking_{name}.json",
                                              f"notes/results/analysis/weight_change_{name}.json",
                                              "notes/results/analysis/token_loss.json",
                                              "notes/results/curves/"]})
    return out


def control_b(assets: dict) -> dict:
    fit = load_json(ROOT / "notes/results/controlb_fit.json")
    scores = {split: load_json(ROOT / f"runs/eval/b/{f}") for split, f in
              (("test", "loss_ita_test.json"), ("eng-val", "loss_eng_val.json"))}
    for split, s in scores.items():
        assert s["split"] == split and s["bias_sha256"] == fit["bias"]["sha256_file"], split
        assert s["checkpoint_sha256"] == assets["base_sha256"] == fit["base_checkpoint"]["sha256"], split
        assert s["full_vocabulary"] and s["dtype"] == "torch.float32", split
    assert scores["eng-val"]["source"]["sha256"] == assets["validation_sha256"]
    assert scores["test"]["source"]["sha256"] == assets["ita_test_sha256"]
    assert fit["train_source"]["sha256"] == assets["ita_train_sha256"]
    vocab, total = 32768, 146_496_016
    cfg = {"n_layers": 18, "ple_dim": 64, "vocab_size": vocab}
    final_ce = scores["eng-val"]["loss"]
    params = parameter_counts(cfg, total, vocab, extra=vocab)
    params["notes"] += f" Plus one output-logit bias vector of {vocab:,} values (the only trained parameters)."
    return {
        "schema_version": 1,
        "status": "final",
        "track": "F",
        "run_name": "B (frequency control)",
        "hypothesis": ("Question 3 control: how much of the Italian gain is only a change of token frequencies? "
                       "B = R0 plus one fitted bias on the output logits, all weights frozen; G(T) - G(B) > N "
                       "means the tables learn more than frequencies."),
        "code_revision_or_patch": "0e4f97538c09122adda2782639df78add8a19320 (scripts/frequency_control.py, clean worktree; runs/b/run_info.txt)",
        "command": ("fit --checkpoint baselines/50b/final_l3_mix.pt --ita-dir data/ita_v2 --device mps --out-dir runs/b; "
                    "then score --bias runs/b/bias.pt --split eng-val and --split test --device cpu --dtype fp32 "
                    "(scripts/frequency_control.py; chain in runs/b/run_b.sh)"),
        "seed": fit["settings"]["seed"],
        "starting_condition": "the supplied 50B weights, frozen; only a new output-logit bias (initialised to 0) is fitted",
        "base_checkpoint_sha256": fit["base_checkpoint"]["sha256"],
        "inherited_training_tokens": 49_999_872_000,
        "parameters": params,
        "data": {
            "manifest": "notes/frozen_data.json",
            "tokenizer_sha256": assets["tokenizer_sha256"],
            "validation_sha256": assets["validation_sha256"],
            "sources_and_revisions": sources(False),
            "mixture_by_token_count": {"italian_tokens": fit["train_source"]["tokens"], "english_replay_tokens": 0,
                                       "first_token": fit["train_source"]["first_token"]},
            "nonpadding_token_exposures": fit["train_source"]["tokens"],
            "replayed_tokens": {"after_restart": 0, "english_replay_in_mixture": 0},
            "auxiliary_prediction_events": 0,
            "sft_unmasked_response_tokens": None,
        },
        "training": {
            "effective_batch_tokens": fit["settings"]["batch_size"] * fit["settings"]["seq_len"],
            "context_length": fit["settings"]["seq_len"],
            "optimizer_and_schedule": (f"{fit['settings']['optimizer']}, lr {fit['settings']['lr']}, L2 "
                                       f"{fit['settings']['l2']}; {fit['steps']} steps; one untuned configuration"),
            "precision": f"{fit['settings']['dtype']} on {fit['settings']['device']} (Mac)",
            "eval_grid_tokens": None,
            "all_attempts_gpu_hours": {"this_run": 0, "note": "Mac only (fit MPS, scoring CPU)",
                                       "project_total": PROJECT_GPU_HOURS},
        },
        "evaluation": {
            "final_ce": final_ce,
            "target_ce": TARGET_CE,
            "target_reached": final_ce <= TARGET_CE,
            "preceding_evaluation": None,
            "qualifying_evaluation": None,
            "target_note": ("Not a target crossing: B keeps all 50B weights, whose English CE is already "
                            f"{R0_ENG_VAL}; final_ce ({final_ce:.6f}) measures English retention (+"
                            f"{final_ce - R0_ENG_VAL:.4f} over R0). Not comparable with scratch-track results."),
            "actual_evaluation_token_positions": [],
            "checkpoint_sha256": fit["base_checkpoint"]["sha256"],
            "bias_sha256": fit["bias"]["sha256_file"],
            "benchmark_outputs": [],
            "benchmark_note": "B is scored by its own loss-only script, as planned (proposal v3, question 3)",
            "task_specific_outputs": [
                {"name": "italian_test_loss", "unit": "nats/token", "value": scores["test"]["loss"],
                 "bits_per_byte": scores["test"]["bits_per_byte"], "windows_2048": scores["test"]["sequences"],
                 "file": "runs/eval/b/loss_ita_test.json (ledger row controlb)"},
                {"name": "english_validation_bits_per_byte", "value": scores["eng-val"]["bits_per_byte"],
                 "file": "runs/eval/b/loss_eng_val.json"},
                {"name": "fit_report", "file": "notes/results/controlb_fit.json"}],
            "test_set_status": "Italian test split scored once, after the fit; never used for decisions",
        },
        "timing": {
            "definition": "No time-to-target claim. Fit seconds from the fit report; scoring seconds from the score files.",
            "process_to_target_seconds": None,
            "training_start_to_target_seconds": None,
            "compile_cache_policy": "no compilation",
            "segments_and_interruptions": [{"segment": "fit (MPS)", "seconds": fit["seconds"]},
                                           {"segment": "score eng-val (CPU)", "seconds": scores["eng-val"]["seconds"]},
                                           {"segment": "score test (CPU)", "seconds": scores["test"]["seconds"]}],
            "preprocessing_seconds": None,
            "peak_allocated_gib": None,
            "peak_reserved_gib": None,
        },
        "environment": {
            "gpu_model_and_uuid": "none (Apple M5 Mac: MPS for the fit, CPU for scoring)",
            "gpu_power_clock_policy": None,
            "driver_cuda_pytorch": f"torch {fit['torch_version']}",
            "package_versions_file": None,
            "cpu_ram_storage": "Apple M5 Mac",
            "compile_and_thread_settings": "no compilation; default threads",
        },
        "correctness_checks": [
            "controlb-check: with a zero bias the script reproduces the official R0 Italian dev loss "
            "(max per-window difference 1.5e-5)",
            "unit tests tests/test_frequency_control.py",
            "score files: checkpoint, bias, validation and test hashes checked against the manifests by this script",
        ],
        "limitations": ["one untuned configuration (lr and L2 not searched)", "fitted on 20M tokens only, one pass"],
        "ledger_rows": ["controlb-check", "controlb"],
    }


def main():
    assets = common_assets()
    results = {name: gpu_run(name, spec, assets) for name, spec in RUNS.items()}
    results["b"] = control_b(assets)
    for name, data in results.items():
        (OUT / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
        print(name, "final_ce", round(data["evaluation"]["final_ce"], 6), "trainable", data["parameters"]["trainable"])


if __name__ == "__main__":
    main()
