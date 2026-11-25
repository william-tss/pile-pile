# Contributing to this project

Team rules for working on the MiniPLE track F project (continued pretraining of the 50B
checkpoint on Italian). They apply to people and to coding agents (Claude Code, Codex,
Antigravity, …). The course rules in `AGENTS.md` always apply as well; if the two ever
disagree, `AGENTS.md` wins.

## Language

Everything in the repository is in English: code, comments, docstrings, CLI/UI text, notes,
ledger, reports, commit messages, PR titles and descriptions.

## Branches and pull requests

`main` must always work: tests pass, and every result in `notes/` is real. Nobody pushes to
`main` directly; every change goes through a pull request.

1. Start from an up-to-date `main` and create one branch per piece of work, named after the
   roadmap stream:

   | Prefix | Stream | Examples |
   |---|---|---|
   | `data/` | Italian and replay data (roadmap Phases 2B–3) | `data/fineweb-filters`, `data/prepare-ita` |
   | `eval/` | evaluation tools and results (Phases 2A, 4, 8) | `eval/evaluate-all`, `eval/loss-ita` |
   | `train/` | training code and runs (Phases 5, 7) | `train/ita-mixture`, `train/pilots` |
   | `docs/` | proposal, report, notes, team rules (Phases 6, 9) | `docs/proposal` |
   | `upstream/` | importing an instructor release | `upstream/v1.0.3` |

   ```bash
   git switch main && git pull
   git switch -c data/fineweb-filters
   ```

2. Keep a branch small and about one topic. Commit with short imperative English messages
   ("Add Italian dev/test loss script").
3. Before opening the PR, run the checks and paste their result in the PR description:

   ```bash
   python3 scripts/check_starter.py
   .venv/bin/python -m unittest discover -s tests
   ```

   plus any check specific to the change (for example a correctness test, or a small run).
4. Push and open the PR against `main`; fill in the template (what, why, roadmap phase, how it
   was checked, what is not covered). A clone that also has the instructor's `upstream` remote
   must first tell `gh` which repository to use, once, otherwise `gh pr create` may target the
   instructor's repository:

   ```bash
   gh repo set-default william-tss/pile-pile   # once per clone
   git push -u origin data/fineweb-filters
   gh pr create --base main
   ```

5. Another team member reviews and approves. Then **squash and merge** and delete the branch.
   The author resolves review comments; agents never merge their own PRs.
6. After a merge, everyone updates their local `main` (`git switch main && git pull`) before
   starting the next branch.

## What never goes into git

- `data/`, `runs/`, `checkpoints/`, `*.pt`, `*.bin` (already in `.gitignore`; the only
  exception is the frozen `baselines/validation/val_l2.bin`);
- files larger than 50 MB;
- credentials, API keys, tokens, cloud or GPU-rental account details.

Large artifacts (prepared data, checkpoints) are shared through the storage agreed by the team,
always with their SHA256 written in the notes.

## Course files and our files

- Never modify `baselines/`.
- Prefer new files for our code (`scripts/…`, `tests/…`, `evals/…`). When a course file must
  change (for example `train.py`), keep the change surgical, add a test, and describe it in
  `notes/training_changes.md`.
- Do not edit course documentation (`README.md`, `docs/`, `templates/`) except to fill in
  templates in copies under `notes/` or the report.
- Instructor updates from `upstream` are imported by one person, on an `upstream/…` branch, as
  a dedicated PR (see the last section).

## Experiments and results

- Every run, pilot or check that produces a number gets a row in `notes/LEDGER.md`, added in
  the same PR that produced it: configuration, exact command, seed, tokens, GPU-hours, result,
  decision. Failed runs are recorded too.
- The ledger only grows at the bottom. If two branches add rows at the same time, keep both rows
  when resolving the conflict.
- Never invent or estimate a result and present it as measured. A number in a note must come
  from a command written next to it.
- The frozen prompt set (`notes/fixed_prompts.json`) and grading rubric are not changed after
  training starts; any change is logged with date and reason.
- Decisions that change the plan (data source, metrics, budget) are written in the relevant note
  with the reason, and in the roadmap.

## Coding agents

The same rules apply to agents, plus:

- an agent works only on a branch created for its task, never on `main`, and never merges;
- it runs the checks above and reports their real output;
- it does not download large data, rent GPUs, or start long runs unless a team member asked for
  that specific action;
- a team member reads the diff before approving the PR.

Where each agent reads these rules: Claude Code reads `CLAUDE.md` (which imports `AGENTS.md`
and this file); Codex reads `AGENTS.md` (which points here). For other agents (for example
Antigravity), point them to this file explicitly at the start of the session.

## Importing an instructor release

```bash
git fetch upstream --tags
git switch -c upstream/v1.0.3 main
git merge v1.0.3            # resolve conflicts, keeping our files and the course's changes
python3 scripts/check_starter.py && .venv/bin/python -m unittest discover -s tests
git push -u origin upstream/v1.0.3 && gh pr create --base main
```
