"""Question 3 of proposal v3 (where Italian is learned): is the Italian gain mostly lexical?

T trains only the token tables (token embedding, tied to the output layer, and the PLE table) on
the same 1B Italian tokens as R1. B is the frequency control: R0 plus one fitted bias on the output
logits (scripts/frequency_control.py), i.e. what a pure change of token frequencies can give.

Definitions (notes/proposal.md, "Primary metrics" and "Question 3"):
- G(run) = Italian test loss of R0 - that of the run (2,441 windows, CPU fp32);
- ratio = G(T) / G(R1), with a 95% interval from the same block-bootstrap draws for numerator and
  denominator (scripts/analyze_replay.ratio_interval);
- G(T) - G(B) = loss(B) - loss(T) on the same windows, with its block-bootstrap SE; noise floor
  N = max(2 * SE, 0.05);
- forgetting F(run) = English validation loss of the run - that of R0 (128 windows); F(T) and
  F_OOD(T) are reported against R1 and R2 (paired differences; HellaSwag gold-ending nats per byte
  with the source-cluster bootstrap of scripts/analyze_replay.py), not part of the verdict.

Verdict (point estimates decide, intervals are reported, as in question 1):
1. precondition: G(R1) > N on the Italian test loss, else no verdict;
2. mostly lexical if G(T) >= 0.7 * G(R1) and G(T) - G(B) > N;
3. needs the transformer if G(T) < 0.3 * G(R1);
4. otherwise intermediate.
Learning-rate qualifier: T used R1's rate. The proposal says the verdict is "under R1's learning
rate" unless the optional T pilots were run, and if they were run and 2x is clearly better, the
verdict carries a note that T's rate was not tuned. The pilots (150M tokens, Italian dev loss, never
the test split) are compared here with the same paired statistics; "clearly better" is taken as a
dev-loss difference larger than its noise floor N (this operational threshold was fixed when this
script was written, after the pilot numbers were known; it is reported as such).

Training-noise reference (optional, not part of the rule): the margin of the verdict, (G(T)/G(R1) -
0.7) * G(R1) in nats, is compared with |D_I|, the Italian dev-loss difference of the two noise pilots
(same configuration, different Italian slices).

Intervals cover evaluation noise only (which windows or items were scored), not training noise.

Example:
  .venv/bin/python scripts/analyze_question3.py --r0 runs/eval/r0 --r1 runs/eval/r1 --r2 runs/eval/r2 \\
      --t runs/eval/t --b runs/eval/b --b-fit notes/results/controlb_fit.json \\
      --tpilots runs/eval/tpilot_1x runs/eval/tpilot_2x --noise-pilots runs/eval/pilot_f runs/eval/noise \\
      --out notes/results/analysis/question3.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_replay import (ENGLISH, ITALIAN, check_course_loss, check_same_items, check_same_windows,  # noqa: E402
                            floor, load_items, load_loss, ood_difference, ratio_interval, run_checkpoint)
from paired_stats import BLOCK, RESAMPLES, SEED, load_windows, paired_difference  # noqa: E402

LEXICAL, TRANSFORMER = 0.7, 0.3
DEV = {"split": "dev", "sequences": 1221, "sequence_length": 2048}


def load_b(directory: Path, fit_path: Path, base_sha: str) -> tuple[dict, dict]:
    """B's two score files: same base checkpoint as R0, the fitted bias, CPU fp32."""
    fit = json.loads(fit_path.read_text())
    windows, reports = {}, {}
    for name, spec in (("loss_ita_test.json", ITALIAN), ("loss_eng_val.json", ENGLISH)):
        w, r = load_windows(directory / name)
        for key, value in spec.items():
            if r[key] != value:
                raise ValueError(f"{directory / name}: {key} is {r[key]}, expected {value}")
        if r["checkpoint_sha256"] != base_sha:
            raise ValueError(f"{directory / name}: B is not built on R0's checkpoint")
        if r["bias_sha256"] != fit["bias"]["sha256_file"]:
            raise ValueError(f"{directory / name}: bias differs from the fit report")
        windows[spec["split"]], reports[spec["split"]] = w, r
    return windows, {"reports": reports, "fit": fit}


def load_pilot_dev(directory: Path) -> tuple[np.ndarray, dict]:
    w, r = load_windows(directory / "loss_ita_dev.json")
    for key, value in DEV.items():
        if r[key] != value:
            raise ValueError(f"{directory}: dev report {key} is {r[key]}, expected {value}")
    if r["device"] != "cpu" or not str(r["dtype"]).endswith("float32"):
        raise ValueError(f"{directory}: expected a CPU fp32 dev evaluation")
    return w, r


def verdict(precondition: bool, ratio: float, t_minus_b: float, n: float) -> str:
    if not precondition:
        return "no verdict: adaptation did not improve Italian"
    if ratio >= LEXICAL and t_minus_b > n:
        return "mostly lexical"
    if ratio < TRANSFORMER:
        return "needs the transformer"
    return "intermediate"


def analyze(r0: Path, r1: Path, r2: Path, t: Path, b: Path, b_fit: Path, tpilots: list[Path] | None = None,
            block: int = BLOCK, resamples: int = RESAMPLES, seed: int = SEED,
            noise_pilots: list[Path] | None = None) -> dict:
    models = {"r0": r0, "r1": r1, "r2": r2, "t": t}
    checkpoints = {name: run_checkpoint(d) for name, d in models.items()}
    if len(set(checkpoints.values())) != len(checkpoints):
        raise ValueError(f"two inputs evaluate the same checkpoint: {checkpoints}")
    ita, ita_rep, eng, eng_rep = {}, {}, {}, {}
    for name, d in models.items():
        ita[name], ita_rep[name] = load_loss(d, "loss_ita_test.json", ITALIAN, checkpoints[name])
        eng[name], eng_rep[name] = load_loss(d, "loss_eng_val.json", ENGLISH, checkpoints[name])
        check_course_loss(d, eng_rep[name])
    b_windows, b_info = load_b(b, b_fit, checkpoints["r0"])
    ita["b"], ita_rep["b"] = b_windows["test"], b_info["reports"]["test"]
    eng["b"], eng_rep["b"] = b_windows["eng-val"], b_info["reports"]["eng-val"]
    check_same_windows(ita_rep)
    check_same_windows(eng_rep)

    def diff(a, c):
        return paired_difference(a, c, block, resamples, seed)

    gain = {n: diff(ita[n], ita["r0"]) for n in ("r1", "r2", "t", "b")}  # R0 - run
    floors = {n: floor(g["se"]) for n, g in gain.items()}
    precondition = gain["r1"]["mean_difference"] > floors["r1"]
    ratio = ratio_interval({"a": ita["t"], "b": ita["r0"]}, {"a": ita["r1"], "b": ita["r0"]}, block, resamples, seed)
    ratio_b = ratio_interval({"a": ita["b"], "b": ita["r0"]}, {"a": ita["t"], "b": ita["r0"]}, block, resamples, seed)
    t_minus_b = diff(ita["t"], ita["b"])  # loss(B) - loss(T) = G(T) - G(B)
    n_tb = floor(t_minus_b["se"])

    forget = {n: diff(eng["r0"], eng[n]) for n in ("r1", "r2", "t", "b")}  # run - R0
    t_vs = {f"F(T) - F({o.upper()})": {**diff(eng[o], eng["t"]), "noise_floor": None} for o in ("r1", "r2")}
    for v in t_vs.values():
        v["noise_floor"] = floor(v["se"])
        v["measurable"] = abs(v["mean_difference"]) > v["noise_floor"]

    loaded = {n: load_items(models[n], "hellaswag") for n in models}
    files = {n: rows for n, (rows, _) in loaded.items()}
    keys = check_same_items(files, "hellaswag")
    ood = {f"F_OOD({n.upper()})": ood_difference(files["r0"], files[n], keys, resamples, seed) for n in ("r1", "r2", "t")}
    ood_vs = {f"F_OOD(T) - F_OOD({o.upper()})": ood_difference(files[o], files["t"], keys, resamples, seed)
              for o in ("r1", "r2")}

    result = {
        "inputs": {**{n: {"directory": str(d), "checkpoint_sha256": checkpoints[n]} for n, d in models.items()},
                   "b": {"directory": str(b), "base_checkpoint_sha256": checkpoints["r0"],
                         "bias_sha256": b_info["fit"]["bias"]["sha256_file"], "fit_report": str(b_fit)}},
        "interval_note": "evaluation noise only (which windows or items were scored), not training noise",
        "italian_gain": gain, "italian_noise_floors": floors,
        "precondition_adaptation_works": precondition,
        "ratio_t_over_r1": ratio,
        "ratio_b_over_t": ratio_b,
        "t_minus_b": {**t_minus_b, "noise_floor": n_tb, "holds": t_minus_b["mean_difference"] > n_tb},
        "thresholds": {"mostly_lexical": LEXICAL, "needs_transformer": TRANSFORMER},
        "verdict": verdict(precondition, ratio["value"], t_minus_b["mean_difference"], n_tb),
        "english_forgetting": forget, "t_forgetting_vs_full_training": t_vs,
        "ood_forgetting": ood, "t_ood_vs_full_training": ood_vs,
    }
    if ratio["ci95"][0] < LEXICAL <= ratio["value"] or ratio["value"] < LEXICAL <= ratio["ci95"][1]:
        result["ratio_interval_note"] = (f"the 95% interval of G(T)/G(R1) contains the {LEXICAL} threshold, so the "
                                         "verdict sits on the boundary within evaluation noise")
    if tpilots:
        if len(tpilots) != 2:
            raise ValueError("--tpilots needs tpilot_1x then tpilot_2x")
        (w1, r1_), (w2, r2_) = load_pilot_dev(tpilots[0]), load_pilot_dev(tpilots[1])
        if r1_["source"]["sha256"] != r2_["source"]["sha256"] or r1_["checkpoint_sha256"] == r2_["checkpoint_sha256"]:
            raise ValueError("T pilots: different dev files or the same checkpoint")
        better = diff(w2, w1)  # loss(1x) - loss(2x): positive when 2x is better
        n_p = floor(better["se"])
        clearly = better["mean_difference"] > n_p
        result["t_pilots"] = {
            "dev_loss": {"tpilot_1x": float(w1.mean()), "tpilot_2x": float(w2.mean())},
            "one_x_minus_two_x": {**better, "noise_floor": n_p}, "two_x_clearly_better": clearly,
            "checkpoints": {"tpilot_1x": r1_["checkpoint_sha256"], "tpilot_2x": r2_["checkpoint_sha256"]},
            "note": "150M tokens, Italian dev split (1,221 windows), CPU fp32; an indication only, not the 1B setting"}
        result["learning_rate_qualifier"] = (
            "T's learning rate was not tuned: at 150M tokens 2x the rate gives a clearly lower Italian dev loss, "
            "so G(T), and with it G(T)/G(R1), is probably under-estimated" if clearly else
            "the T pilots do not show a clearly better 2x rate")
    else:
        result["learning_rate_qualifier"] = "under R1's learning rate (T pilots not supplied)"
    margin = (ratio["value"] - LEXICAL) * gain["r1"]["mean_difference"]
    result["margin_above_lexical_threshold_nats"] = margin
    if noise_pilots:
        if len(noise_pilots) != 2:
            raise ValueError("--noise-pilots needs pilot_f then noise")
        (wa, ra), (wb, rb) = load_pilot_dev(noise_pilots[0]), load_pilot_dev(noise_pilots[1])
        if ra["source"]["sha256"] != rb["source"]["sha256"]:
            raise ValueError("noise pilots: different dev files")
        d_i = float(wb.mean() - wa.mean())
        result["training_noise_reference"] = {
            "d_i_noise_minus_pilot_f_dev": d_i, "abs_d_i": abs(d_i), "verdict_margin_nats": margin,
            "margin_larger_than_abs_d_i": margin > abs(d_i),
            "note": ("one pair of 150M-token full-training pilots on different Italian slices (Italian dev, CPU "
                     "fp32): a rough training-noise reference with one degree of freedom, not part of the rule")}
    return result


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("r0", "r1", "r2", "t", "b"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--b-fit", type=Path, required=True, help="notes/results/controlb_fit.json")
    p.add_argument("--tpilots", type=Path, nargs=2, metavar=("TPILOT_1X", "TPILOT_2X"))
    p.add_argument("--noise-pilots", type=Path, nargs=2, metavar=("PILOT_F", "NOISE"),
                   help="optional training-noise reference on the Italian dev loss")
    p.add_argument("--block", type=int, default=BLOCK)
    p.add_argument("--resamples", type=int, default=RESAMPLES)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    result = analyze(args.r0, args.r1, args.r2, args.t, args.b, args.b_fit, args.tpilots,
                     args.block, args.resamples, args.seed, args.noise_pilots)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    r, tb = result["ratio_t_over_r1"], result["t_minus_b"]
    print(f"verdict: {result['verdict']} ({result['learning_rate_qualifier']})")
    print(f"  G(T)/G(R1) = {r['value']:.4f}  95% {r['ci95']}")
    print(f"  G(T) - G(B) = {tb['mean_difference']:.4f}  SE {tb['se']:.4f}  N {tb['noise_floor']:.4f}")
    return result


if __name__ == "__main__":
    main()
