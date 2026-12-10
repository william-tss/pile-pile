# Extra run `t_replay`: token tables only, with 10% English replay

Plan written on 2026-12-10, before the run. **Post hoc:** the run is not in the frozen proposal
(`notes/proposal.md`) and was chosen after seeing the results of R1, R2 and T. It must be labelled so
wherever it is reported, and it changes no verdict of questions 1–3.

## Question

T (tables only, 100% Italian) forgets English as much as R1; R2 (all parameters, 10% replay) forgets
much less. Does 10% replay also protect English when only the token tables can change?

| | 100% Italian | 90% Italian / 10% English |
|---|---|---|
| All parameters | R1 | R2 |
| Token tables only | T | **`t_replay`** |

## Run

`LR_SCALE=1.0 bash scripts/run_adapt.sh t_replay`: same initial 50B, seed 1337, token budget, schedule
and learning rate as T. `tests/test_run_adapt.py` checks that only the replay share (and the output
folder) differs from T, and only the trainable parameters (and the output folder) from R2.

## Reading the result

Final evaluation on the Mac CPU in fp32, as for R1, R2 and T. References from
`notes/results/{r0,t}_summary.json`: English validation loss R0 2.7963, T 4.3997; Italian test loss
R0 4.2158, T 2.5606. F and G are the forgetting and the Italian gain defined in the proposal.

The thresholds of question 1 are reused, with T in the place of R1:

- *Replay protects the tables too* if F(t_replay) / F(T) ≤ 0.5 (English loss at most about 3.598)
  **and** G(t_replay) / G(T) ≥ 0.9 (Italian test loss at most about 2.726), with the other conditions of
  question 1 (noise-pilot difference and out-of-domain English) also met.
- If the first ratio is above 0.5, the protection seen in R2 needs the transformer blocks to some
  extent; if the second is below 0.9, replay costs more Italian in the tables than the 0.9 allowed.
- Both ratios are reported next to those of R2 against R1, whatever the outcome.

Limits: one seed, and T's learning rate was not tuned for tables-only training (T pilots,
`notes/day2/README.md`); `t_replay` keeps the same rate so that only the replay share changes.

## Budget

Used so far: 22.70 of 30 GPU-hours and 7.64 of 10 $ (ledger row `cost-reconcile`); credit on
2026-12-10: 2.36 $. T took 2.92 h at about 97,000 tokens/s. On a host as slow as Day 1 the run would
not fit the remaining budget, so the measured speed is checked in the first minutes and the run is
stopped if the projected total exceeds the remaining hours or credit.
