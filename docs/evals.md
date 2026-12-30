# Does the contract help a model?

It measurably does, and by less than a validator alone would tell you.
The [eval harness](https://github.com/jmlopezfabian/JsonPlot/tree/main/evals)
puts 144 natural-language requests, over three DataFrames, through a model under four prompts, and asks two questions of every answer.
Does the contract validate? And does it draw the chart that was asked for —
same chart type, same columns in the same roles, same aggregation, same rows?

## The chart that was asked for

Or a rejection where nothing could be drawn:

| model | bare | vega_lite | briefing | briefing+repair |
| --- | ---: | ---: | ---: | ---: |
| `qwen2.5:7b-instruct` | 28/144 | 39/144 | 79/144 | 89/144 |
| `gemma4:e4b` | 25/144 | 18/144 | 86/144 | 84/144 |
| `llama3.2:3b` | 15/144 | 15/144 | 40/144 | 39/144 |

## A contract that merely passes `jp.validate`

Whatever it draws:

| model | bare | vega_lite | briefing | briefing+repair |
| --- | ---: | ---: | ---: | ---: |
| `qwen2.5:7b-instruct` | 51/144 | 43/144 | 98/144 | 123/144 |
| `gemma4:e4b` | 36/144 | 4/144 | 115/144 | 134/144 |
| `llama3.2:3b` | 0/144 | 0/144 | 107/144 | 113/144 |

## How to read them

`bare` is the columns plus a sentence naming the flat keys; `vega_lite` asks for
Vega-Lite and lets the dialect translate it; `briefing` is the
[generated contract](CONTRACT.md); `briefing+repair` sends the validator's errors
back once.

Read the two tables together. The briefing is worth about as much as it looks on
the second one and rather less on the first, and the repair round is where they
come apart: for qwen it buys twenty-five contracts that validate and ten that
are right, for gemma nineteen that validate and two fewer that are right. Most
of what a repair loop fixes is a contract that still draws the wrong chart,
because a loop that retries until the validator is happy is optimizing for the
validator. Fifteen of the requests cannot be drawn at all — a 3D surface, one
bar per respondent — and there a refusal is the right answer, which is the other
thing the second table cannot see.

## Reproducing them

Every answer is recorded in `evals/runs/`, so the command replays the tables on a
machine with no model installed, and a test fails when the first one stops
matching.

```bash
# replay both tables
uv run evals --split readme core --model qwen2.5:7b-instruct gemma4:e4b llama3.2:3b

# ask a model again wherever the prompt has changed
ollama serve &
uv run evals --split readme core --live
```

Which part of the briefing is doing the work is a separate question:
[What pays the rent](blog/paying-the-rent.md).
