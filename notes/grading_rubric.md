# Qualitative grading rubric

Frozen on 2026-11-24 together with `notes/fixed_prompts.json`. Used to grade the outputs
produced by `scripts/fixed_prompts.py`. This is a qualitative check that complements the
losses and ItaEval; it is never reported as a benchmark score.

## What is graded

Only the **continuation** (the text after the prompt), in the **target language** = the
prompt's language (`it` or `en`). Grade every output: greedy and the three sampled seeds.

| Criterion | Values | Rule |
|---|---|---|
| `language` | yes / no | **yes** if the whole continuation is in the target language. Proper names, numbers, and single loanwords are fine. Any clause in another language → **no**. |
| `grammar` | yes / no | **yes** if there is no clear grammar error in the target language: article/noun gender and number agreement, verb forms, prepositions. If `language` is no, `grammar` is **no**. |
| `coherence` | 1 / 2 / 3 | **1**: nonsense, word salad, or a repetition loop. **2**: locally sensible but drifts off topic, contradicts itself, or ends in nonsense. **3**: on topic and sensible throughout (facts may still be wrong). |
| `loop` | yes / no | **yes** if the same phrase repeats 3 or more times in a row. |

Factual correctness is not graded: it is noted in a free-text `note` column when relevant
(for example it06 should mention the Po).

## Examples from the 50B baseline

| Output (continuation in bold) | language | grammar | coherence | loop |
|---|---|---|---|---|
| La capitale d'Italia è **la sistema della sistema della sistema…** | yes | no ("la sistema") | 1 | yes |
| Mi piace la pizza**, a classic dish in Italy, is celebrated for…** | no | no | 2 | no |
| Il sistema sanitario italiano**, va tener a su casi para obtener una casa…** | no (Spanish) | no | 1 | no |
| The capital of France is **Paris. Paris is the capital of France, a city which is located on the river…** | yes | yes | 2 | no |
| The main causes of global warming are **the burning of fossil fuels and deforestation. To reduce the emissions…** | yes | yes | 3 | no |

## Procedure (blind)

1. Grade only when comparing models (Phase 8): the baseline is graded together with R1/R2,
   not on its own, so the same graders apply the same standard to every model.
2. Shuffle all outputs of the same prompt across models and hide the model labels; grade
   from a sheet with columns `item, prompt_id, variant, seed, continuation, language,
   grammar, coherence, loop, note`. Unblind only after every row is graded.
3. Each output is graded by two team members independently; disagreements are discussed
   and the agreed value is recorded, keeping both original values.
4. Report per model and language: share of `language` = yes, share of `grammar` = yes,
   mean `coherence`, share of `loop` = yes, with the number of outputs (12 Italian
   prompts × 4 = 48, 8 English prompts × 4 = 32). With so few items, report the counts and
   treat small differences as not meaningful.
