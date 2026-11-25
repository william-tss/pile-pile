# Changes to the training code (Phase 5A)

Each change: what it does, why, how it is checked.

## `train.py --init-weights PATH` (2026-11-25)

**What.** Starts a new training stage from the model weights of a trusted checkpoint:
only `state["model"]` is loaded. The optimizer is new (empty MuonAdamW state), the step
counter starts at 0, and the learning-rate schedule is the one given on the command line
(warmup, stable, linear decay to zero). Data positions and RNG states of the checkpoint are
ignored.

**Why.** Track F adapts the 50B English model to Italian with continued pretraining. `--resume`
would also restore the English optimizer state, the finished schedule (learning rate already
at zero) and the English data positions, and the rules forbid using it to start an adaptation.

**Checks done by the code** (`load_initial_weights` in `train.py`):

- architecture: every non-runtime field of the checkpoint's `model_config` must equal the model
  built by `train.py` (course architecture, context 2,048); only `attn_backend`, `loss_backend`,
  `ce_chunk_size`, `gradient_checkpointing` may differ, since they choose kernels or memory
  strategies and do not change the computed function;
- tensors: same names and shapes, nothing missing or extra, then `load_state_dict(strict=True)`;
- `--init-weights` together with `--resume` is refused;
- `--seq-len` may be shorter than 2,048 (useful for small tests on the Mac).

**Lineage.** The run records `init_weights` = {path, sha256, source completed steps, source
training tokens} in the `start` event of `metrics.jsonl` and in `schedule` inside every
checkpoint it saves. Resuming such a run keeps the recorded lineage.

**Tests** (`tests/test_init_weights.py`):

```bash
.venv/bin/python -m unittest tests.test_init_weights -v                       # fast, tiny model
RUN_50B_INIT_CHECK=1 .venv/bin/python -m unittest tests.test_init_weights -v  # + real 50B (~2 min)
```

- tiny model: every tensor copied, lineage correct, runtime-only fields allowed, architecture
  mismatch / missing tensor / extra tensor / non-training file refused, parser default unchanged;
- real 50B (run on 2026-11-25, Mac CPU fp32): 146,496,016 parameters, sha256 equal to the
  manifest, 49,999,872,000 source tokens, and the validation loss right after loading is
  **2.796270**, equal to `scripts/evaluate_loss.py` on the original checkpoint with the same
  settings (2.796269528567791, tolerance 1e-6). The training log value on GPU in bf16 is
  2.799718 (difference 0.0034, expected from bf16 vs fp32).

**Not covered yet.** The full `main()` path with `--init-weights` needs prepared training data;
it is exercised in the Phase 5C mini-run on the Mac. `scripts/train.sh` is unchanged and still
launches only scratch or `--resume` runs; the adaptation launcher comes with the Italian data
and mixture options.
