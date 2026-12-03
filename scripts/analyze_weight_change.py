"""Where does adaptation change the model? Relative weight change per module and per layer.

Planned analysis of the proposal. For two checkpoints (normally R0 and an adapted run) it computes,
for every parameter, the relative change ||W_after - W_before|| / ||W_before|| (Frobenius norms),
and aggregates by group as sqrt(sum ||dW||^2) / sqrt(sum ||W||^2):

- tables: token embedding (also the tied output layer), per-layer embeddings (PLE);
- per block type across layers: attention matrices, MLP matrices, PLE gates/projections, norms
  and attention sinks; and the PLE context projection;
- per layer: everything in blocks.<i> (`layer:<i>`), and only its matrices (`layer_matrices:<i>`:
  attention, MLP and PLE projections, without the RMSNorm weights and attention sinks). The vector
  weights can have a much larger norm than the matrices in the later layers and barely change, so
  they dilute `layer:<i>`; compare layers with `layer_matrices:<i>` (notes/day2/README.md).

Comparing R1 with T shows where full training moves the model against what tables-only
training can move. CPU only; reads two checkpoints.

Example:
  .venv/bin/python scripts/analyze_weight_change.py baselines/50b/final_l3_mix.pt runs/r1/final.pt \
      --out runs/analysis/weight_change_r1.json
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re

import torch


def group_of(name: str) -> str:
    if name in ("token_embedding.weight", "ple_embedding.weight"):
        return "tables"
    if name.startswith("ple_context"):
        return "ple_context"
    if name == "final_norm.weight" or name.endswith(("norm.weight", "sink_logits")):
        return "norms_and_sinks"
    if ".attn." in name:
        return "attention"
    if ".mlp." in name:
        return "mlp"
    if ".ple." in name:
        return "ple_block"
    return "other"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    # Only load trusted instructor or self-produced checkpoints: full training states use pickle.
    before = torch.load(args.before, map_location="cpu", weights_only=False)["model"]
    after = torch.load(args.after, map_location="cpu", weights_only=False)["model"]
    if set(before) != set(after):
        raise ValueError("The checkpoints have different parameter names")

    sums = defaultdict(lambda: [0.0, 0.0, 0])  # group -> [sum ||dW||^2, sum ||W||^2, parameters]
    parameters = {}
    for name in sorted(before):
        w0, w1 = before[name].double(), after[name].double()
        delta, norm = float((w1 - w0).norm() ** 2), float(w0.norm() ** 2)
        keys = [f"group:{group_of(name)}", "all"]
        layer = re.match(r"blocks\.(\d+)\.", name)
        if layer:
            keys.append(f"layer:{int(layer.group(1)):02d}")
            if w0.dim() >= 2:
                keys.append(f"layer_matrices:{int(layer.group(1)):02d}")
        for key in keys:
            sums[key][0] += delta
            sums[key][1] += norm
            sums[key][2] += w0.numel()
        parameters[name] = {"relative_change": math.sqrt(delta / norm) if norm else None, "numel": w0.numel()}

    summary = {key: {"relative_change": math.sqrt(d / n) if n else None, "parameters": count,
                     "changed": d > 0}
               for key, (d, n, count) in sorted(sums.items())}
    report = {"before": str(args.before), "after": str(args.after), "summary": summary, "parameters": parameters}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{'group / layer':22s} {'parameters':>12s} {'relative change':>16s}")
    for key, row in summary.items():
        value = "-" if row["relative_change"] is None else f"{row['relative_change']:.6f}"
        print(f"{key:22s} {row['parameters']:12,d} {value:>16s}")


if __name__ == "__main__":
    main()
