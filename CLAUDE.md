@AGENTS.md
@CONTRIBUTING.md

## Our project context

- **Chosen track: F** — continued pretraining of the 50B checkpoint on Italian text, measuring forgetting of English and, if needed, using English replay data.
- **Hardware:** development and testing on a Mac M5 (CPU/MPS, tiny models only). Real runs happen on an RTX 3090 rented by the hour: minimise GPU time and verify everything possible locally first.
- **We are beginners in this domain:** explain technical choices simply.
- **Language:**
  - Chat replies to the student: Italian.
  - Everything else in the project is English: code, comments, docstrings, CLI/UI text, notes, ledger, reports, commit messages, PR descriptions.
  - Prompts or instructions written for other coding agents (e.g. opencode) must be in English.
- **Fixed rules:**
  - never modify files in `baselines/`;
  - never use `--resume` to start the adaptation (adaptation is a new training stage that loads pretrained weights, not the resumption of a run);
  - never invent results, scores, GPU timings, or completed runs.
- Record every run in `notes/LEDGER.md`.
- `scripts/play_mac.py` is an exploration tool for the Mac (generate / tokens / loss); it is not an official evaluation and does not replace `scripts/evaluate_loss.py` or `scripts/evaluate.py`.
