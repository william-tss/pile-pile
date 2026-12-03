# Example generations (blind grading)

Prompts drawn at random, not hand-picked; greedy output of every model, with the agreed grades
(language / grammar / coherence / loop, `notes/grading_rubric.md`). Made with:

```bash
.venv/bin/python scripts/blind_examples.py notes/blind_grading/agreed.csv --key notes/blind_grading/key.json --it 2 --en 1 --seed 1234 --out notes/blind_grading/examples.md
```

## it08 (it)

**Prompt:** Le principali cause del riscaldamento globale sono

| Model | Continuation | Lang. | Gram. | Coh. | Loop |
|---|---|---|---|---|---|
| R0 | dei sistemi di l'internationale, e la sistema de la sistema de la sistema de la sistema de la sistema de | no | no | 1 | yes |
| R1 | : - La combustione di combustibili fossili - La combustione di combustibili fossili - La combustione di combustibili fossili - La combustione di combust | yes | yes | 1 | yes |
| R2 | il cambiamento climatico, l’inquinamento atmosferico e l’inquinamento atmosferico. Le cause del riscaldamento glob | yes | yes | 2 | no |
| T | quelle di una sistemazione di sistemi di sistemi di sistemi di sistemi di sistemi di sistemi | yes | yes | 1 | yes |

## it02 (it)

**Prompt:** Mi piace la pizza

| Model | Continuation | Lang. | Gram. | Coh. | Loop |
|---|---|---|---|---|---|
| R0 | , la piace la pizza, la piace la pizza, la piace la pizza, la piace la pizza, la piace la pizza, la piace la pizza, la piace | yes | no | 1 | yes |
| R1 | , ma non la pizza. La pizza è una cosa che non si può fare. La pizza è una cosa che non si può fare. | yes | yes | 2 | no |
| R2 | , la pizza è una cosa che mi piace molto, ma non mi piace la pizza. La pizza è una cosa che mi piace molto, ma | yes | yes | 2 | no |
| T | ? Ecco la ricetta per il pomodoro. Il pomodoro è una pianta di pomodoro, pomodoro e basilico che si prepar | yes | yes | 2 | no |

## en01 (en)

**Prompt:** The capital of France is

| Model | Continuation | Lang. | Gram. | Coh. | Loop |
|---|---|---|---|---|---|
| R0 | Paris. The capital of the United States is Washington. The capital of the United Kingdom is London. The capital of the United States is Washington. The capital of the United Kingdom is London. The capital | yes | yes | 2 | no |
| R1 | a place where the people are able to find themselves and to share their experiences. The capital is a place where the people are able to find themselves and to share their experiences. The capital is a place | yes | yes | 2 | no |
| R2 | the capital of the French Revolution. The capital of France is the capital of the French Revolution. The capital of France is the capital of the French Revolution. The capital of France is the capital of the | yes | yes | 1 | yes |
| T | aperta a tutti i giorni Il 20 gennaio 2019, il 20 settembre, il 20 settembre, il | no | no | 1 | no |
