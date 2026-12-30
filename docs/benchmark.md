# Contracts or matplotlib code?

Is a contract better than asking the model for matplotlib code? For getting the
right chart, **it depends on the model**. With `qwen2.5:7b-instruct` the contract
draws more of the charts asked for. With `gemma4:e4b`, code does, by a wide
margin. What a contract gives with any model is that nothing the model writes is
executed.

## Right charts

The requests that can be drawn, out of the eval's 144. *Silent wrong* is a chart
that is handed back and is not the one asked for; *loud failure* is an error or a
refusal.

`qwen2.5:7b-instruct`, 129 requests:

| model | condition | ran | right chart | silent wrong | loud failure | of which declined |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:7b-instruct` | bare | 50 | 14 | 36 | 79 | 0 |
| `qwen2.5:7b-instruct` | briefing | 96 | 66 | 30 | 33 | 0 |
| `qwen2.5:7b-instruct` | briefing+repair | 117 | 80 | 37 | 12 | 0 |
| `qwen2.5:7b-instruct` | matplotlib | 82 | 44 | 38 | 47 | 3 |
| `qwen2.5:7b-instruct` | matplotlib+repair | 113 | 57 | 56 | 16 | 3 |

`gemma4:e4b`, 119 requests, with no repair round for the code:

| model | condition | ran | right chart | silent wrong | loud failure | of which declined |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `gemma4:e4b` | bare | 30 | 10 | 20 | 89 | 0 |
| `gemma4:e4b` | briefing | 102 | 71 | 31 | 17 | 0 |
| `gemma4:e4b` | briefing+repair | 110 | 76 | 34 | 9 | 0 |
| `gemma4:e4b` | matplotlib | 112 | 99 | 13 | 7 | 0 |

`bare` gives the model the columns and the names of the contract's keys;
`briefing` adds the generated contract; `+repair` sends the errors, or the
traceback, back once.

Without the briefing, contracts lose to code with both models: a model has seen
a great deal of matplotlib and has never seen this contract.

The same requests, paired (exact McNemar test):

| model | contract vs code | right: contract − code | only contract | only code | p | silent wrong: contract − code | p  |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:7b-instruct` | briefing vs matplotlib | +22 | 40 | 18 | 0.005 | -8 | 0.358 |
| `qwen2.5:7b-instruct` | briefing+repair vs matplotlib+repair | +23 | 41 | 18 | 0.004 | -19 | 0.023 |
| `gemma4:e4b` | briefing vs matplotlib | -28 | 7 | 35 | <0.001 | +18 | 0.001 |
| `gemma4:e4b` | briefing+repair vs matplotlib | -23 | 8 | 31 | <0.001 | +21 | <0.001 |

## Cost

Means per request, on the machine that recorded them:

| model | condition | prompt tokens | output tokens | seconds | repaired | empty answers | cut off |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `qwen2.5:7b-instruct` | briefing | 4488 | 105 | 2.6 | 0 | 0 | 0 |
| `qwen2.5:7b-instruct` | matplotlib | 491 | 111 | 2.6 | 0 | 0 | 0 |
| `gemma4:e4b` | briefing | 4741 | 122 | 12.4 | 0 | 0 | 0 |
| `gemma4:e4b` | matplotlib | 498 | 509 | 10.8 | 0 | 0 | 0 |

The briefing makes the prompt about nine times longer. `gemma4:e4b` reasons
before it writes code and does not when it is held to JSON, which is where its
extra output tokens come from. Part of its advantage with code may be that
reasoning; this benchmark does not separate the two.

## How it was measured

- The code prompt gives the same request and column description as the contract
  prompts, the library versions, and a way to say the request cannot be drawn.
- Each answer ran in a macOS sandbox with no network, no subprocesses and no
  access to the home directory. What it drew was recorded, so a replay runs no
  model code.
- Both sides are held to the same meaning of right: same chart type, same columns
  in the same roles, same aggregation, same rows. For code it is read back from
  the bars, lines and points of the figure. Colours, sizes and label formats are
  not judged.

**Checking the judge.** For `qwen2.5:7b-instruct` with repair, every answer that
drew something was checked by hand: the code of the 57 judged wrong, and the
image of the 56 judged right. One was wrongly rejected and the scorer was fixed.
One accepted histogram has a bar per value and is hard to read. For `gemma4:e4b`,
25 of the 99 judged right were checked, and all were.

Some rejections are a matter of opinion, such as a standard deviation as bars
where a box plot was expected. Accepting those on both sides (11 for code, 4 for
contracts) leaves `qwen2.5:7b-instruct` with repair at 84 against 68 (p = 0.033),
and without repair at 68 against 53, which is no longer conclusive (p = 0.058).

## Limits

- Two small local models, one run each at temperature 0, over three DataFrames.
  Nothing here says how a large model does, and the gap between these two
  suggests that better coders may do better with code.
- The `gemma4:e4b` run was stopped at request 133 of 144. Ten drawable requests
  in Spanish are missing, and it has no repair round for the code.
- The code prompt was chosen among several on 20 of these same requests, which
  favours code a little.
- The requests are ones a contract was designed for. Code can draw charts a
  contract cannot express.

## Reproducing it

```bash
uv run evals benchmark             # replays the recording: no model, no model code
uv run evals benchmark --execute   # runs the recorded code again (macOS)
```
