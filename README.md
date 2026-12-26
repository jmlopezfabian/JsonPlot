# JsonPlot

A JSON contract and a `DataFrame` go in; a matplotlib figure comes out.

**[Documentation →](https://jmlopezfabian.github.io/JsonPlot/)** · [gallery](https://jmlopezfabian.github.io/JsonPlot/gallery/) · [the contract](https://jmlopezfabian.github.io/JsonPlot/CONTRACT/) · [agents](https://jmlopezfabian.github.io/JsonPlot/agents/) · [what pays the rent](https://jmlopezfabian.github.io/JsonPlot/blog/paying-the-rent/)

```python
import jsonplot as jp

spec = {
    "viz_type": "bar",
    "x_axis": "region",
    "y_axis": "revenue",
    "agg": "sum",
    "title": "Revenue by region",
}
fig = jp.plot(spec, df)
```

Built for contracts written by an agent: a spec can be validated before anything
is drawn, and failures come back as structured objects (`code`, `path`, `hint`,
`did_you_mean`) rather than tracebacks.

```python
errs = jp.validate(spec, df)          # -> list[SpecError], draws nothing
ctx  = jp.contract(df)                # -> the whole contract, for the prompt
```

## Why a contract instead of generated code

Asking a model for a chart usually means asking it for matplotlib code: you
execute arbitrary code, it fails in unpredictable ways, and there is no way to
check the request before running it. A contract inverts that. The agent produces
**data**, not code — an object declaring the chart type and which column goes in
which visual channel — and the framework is the only thing that touches
matplotlib. That buys three things generated code cannot: the request can be
validated up front, it can be versioned and cached like any other data, and when
it is wrong the failure is actionable.

## Install

```bash
pip install jsonplot                       # matplotlib only
pip install "jsonplot[seaborn,streamlit]"  # with the optional extras
```

Until 0.2.0 is on PyPI, use
`pip install "jsonplot[seaborn,streamlit] @ git+https://github.com/jmlopezfabian/JsonPlot"`.
From a clone of the repository, `uv sync` installs everything the tests need.

## Three dialects

The flat dialect is what an agent writes first. It normalizes into the canonical
spec, which is what the framework actually executes:

```json
{"viz_type": "bar", "x_axis": "date", "y_axis": "revenue",
 "group_by": "region", "agg": "sum"}
```

```json
{
  "viz_type": "bar",
  "encoding": {
    "x":     {"field": "date",    "type": "temporal"},
    "y":     {"field": "revenue", "type": "quantitative", "aggregate": "sum"},
    "color": {"field": "region",  "type": "nominal"}
  }
}
```

Both are accepted everywhere. When a contract carries both, the canonical block
wins.

**Vega-Lite is accepted too.** `mark`, `timeUnit`, `shape`, `row`/`column`,
`"type": "Q"`, a channel-level `sort` or `stack`, `width`/`height`, `$schema` —
all translated. What has no equivalent here (`transform`, `layer`, `params`, a
`data` source) is not silently ignored: it fails with a hint naming what to use
instead.

```json
{"mark": "bar",
 "encoding": {"x": {"field": "revenue", "type": "Q", "aggregate": "sum"},
              "y": {"field": "region", "type": "N"}}}
```

That one draws horizontal bars, because in Vega-Lite that is what swapping the
channels means.

## Chart types

`bar`, `line`, `area`, `scatter`, `hist`, `box`, `heatmap` on matplotlib; `bar`,
`line`, `scatter`, `hist`, `box`, `violin`, `heatmap` on seaborn. Channels: `x`,
`y`, `color`, `size`, `style`, `facet`, with aggregation, `time_unit`, `bin`,
filters, sorting, limits, stacking and horizontal orientation. Axes take a
`domain` and `style.reference_lines`; `layers` draws up to three more measures
over a bar, line or area, on the same or a second y axis (matplotlib only).
New chart types can be [registered](docs/architecture.md#core-and-backends) from
your own package.

Not every type takes every option, and `jp.validate` says so: what a contract
asks for is either drawn or rejected with a hint, never silently ignored.

## Telling a model what to write

`jp.contract(df)` writes the contract out: the chart types and the channels each
one takes, the vocabulary, the flat dialect's keys, the rules the validator
enforces, and the columns of this DataFrame. It is **generated from the
definitions the framework executes** — the capability table, the `Literal`s in
the models, the installed renderers, the palettes — so it cannot describe a
version of the framework that no longer exists. Add a chart type and it appears
in the next prompt; a test fails if you add one and say nothing about it.

```python
jp.contract(df)                                   # markdown, for a prompt
jp.contract(format="json")                        # schema + capabilities + vocabulary
jp.tool_definition()                              # for tool-calling
agent.context(df, sections=("types", "rules"))    # when the budget is tight
```

It measurably helps, and by less than a validator alone would tell you.
`uv run evals` puts 144 natural-language requests, over three DataFrames,
through a model under four prompts, and asks two questions of every answer.
Does the contract validate? And does it draw the chart that was asked for —
same chart type, same columns in the same roles, same aggregation, same rows?

The chart that was asked for, or a rejection where nothing could be drawn:

| model | bare | vega_lite | briefing | briefing+repair |
| --- | ---: | ---: | ---: | ---: |
| `qwen2.5:7b-instruct` | 28/144 | 39/144 | 79/144 | 89/144 |
| `gemma4:e4b` | 25/144 | 18/144 | 86/144 | 84/144 |
| `llama3.2:3b` | 15/144 | 15/144 | 40/144 | 39/144 |

A contract that merely passes `jp.validate`, whatever it draws:

| model | bare | vega_lite | briefing | briefing+repair |
| --- | ---: | ---: | ---: | ---: |
| `qwen2.5:7b-instruct` | 51/144 | 43/144 | 98/144 | 122/144 |
| `gemma4:e4b` | 36/144 | 4/144 | 115/144 | 134/144 |
| `llama3.2:3b` | 0/144 | 0/144 | 107/144 | 113/144 |

`bare` is the columns plus a sentence naming the flat keys; `vega_lite` asks for
Vega-Lite and lets the dialect translate it; `briefing` is the generated
contract; `briefing+repair` sends the validator's errors back once.

Read the two tables together. The briefing is worth about as much as it looks on
the second one and rather less on the first, and the repair round is where they
come apart: for qwen it buys twenty-four contracts that validate and ten that
are right, for gemma nineteen that validate and two fewer that are right. Most
of what a repair loop fixes is a contract that still draws the wrong chart,
because a loop that retries until the validator is happy is optimizing for the
validator. Fifteen of the requests cannot be drawn at all — a 3D surface, one
bar per respondent — and there a refusal is the right answer, which is the other
thing the second table cannot see.

Every answer is recorded in `evals/runs/`, so the command replays the tables
above on a machine with no model installed, and a test fails when the first one
stops matching. To ask the model again:

```bash
ollama serve &
uv run evals --live
```

`docs/CONTRACT.md` is a committed snapshot of the same document.

## From the terminal

```bash
jsonplot render contract.json data.csv -o chart.png
jsonplot validate contract.json data.csv   # exits 1 and writes the errors as JSON
jsonplot describe data.csv                 # the context block for the prompt
jsonplot contract data.csv                 # the whole contract, for the prompt
jsonplot contract -o docs/CONTRACT.md --check   # exits 1 if the snapshot drifted
jsonplot schema                            # the contract's JSON Schema
jsonplot types                             # available types and backends
```

## In Streamlit

```python
import jsonplot.streamlit as jps

jps.st_plot(spec, df)                 # draws it, or shows the errors
png = jps.png(spec, df)               # bytes, for st.download_button or a cache
```

`st_plot` returns `[]` when it drew and the list of `SpecError` when it could
not: in an app, a contract the data does not support should show what is wrong,
not take the page down. It also picks up the app's light or dark appearance
(unless the contract chose a theme), draws on a transparent surface so the chart
sits on the app's own background, and never leaves a figure open — otherwise
every rerun would leak one.

```python
jps.st_plot(spec, df, target=col2, theme="dark", errors="raise")
```

## Dashboards

A JSON contract and a DataFrame make a whole Streamlit page — filters, KPIs,
charts, tables, text — with no generated code executed:

```python
import jsonplot.streamlit as jps

jp.validate_dashboard(page, df)       # every error at once, nested charts included
jps.st_dashboard(page, df, interactive=True)
```

`uv run streamlit run examples/dashboard_app.py` runs one; the syntax is in
[Dashboards](https://jmlopezfabian.github.io/JsonPlot/dashboard/).

## Interactive charts

`jp.to_vega_lite(spec, df)` turns the same contract into Vega-Lite, with
tooltips. pandas computes every number, so it shows the data the image shows.
Also `st_plot(..., interactive=True)` and `jsonplot vega-lite contract.json
data.csv`. See [Interactive charts](https://jmlopezfabian.github.io/JsonPlot/interactive/).

## MCP server

Any MCP client can chart local CSV, Parquet and JSON files, inside the
directories you allow:

```bash
uv tool install ".[mcp]"
claude mcp add jsonplot -- jsonplot-mcp --root /absolute/path/to/data
```

See [the MCP page](https://jmlopezfabian.github.io/JsonPlot/mcp/) for the tools and what the server refuses to do.

## Examples

```bash
uv run python examples/gallery.py out/
uv run streamlit run examples/streamlit_app.py   # a live contract editor
```

`examples/pydantic_ai_agent.ipynb` wires the whole thing to a
[Pydantic AI](https://ai.pydantic.dev) agent running on a local model: the
contract is the agent's `output_type`, `jp.validate` is an `output_validator`,
and `ModelRetry` carries the structured errors back — the repair loop with no
loop to write. It also holds a conversation (`message_history`), diffing each
follow-up against the previous contract so the drift a small model introduces is
visible rather than merely plausible. Committed with its output, so it reads
without running.

## Tests

```bash
uv run pytest
```

See `docs/architecture.md` for the pipeline, the error model, and how to add a
chart type or a backend.

## The documentation site

```bash
uv sync --group docs
uv run --group docs mkdocs serve
```

The gallery, the CLI reference and the contract page are **generated during the
build** by `scripts/gen_docs.py` — the charts are rendered, the CLI help comes
from argparse, the error codes from the `Code` class. A push to `main` deploys
it to GitHub Pages (`.github/workflows/docs.yml`), and the workflow refuses to
deploy if `docs/CONTRACT.md` no longer matches what the code generates.

## License

MIT — see [LICENSE](https://github.com/jmlopezfabian/JsonPlot/blob/main/LICENSE). Use it, change it, ship it in something you sell;
just keep the copyright notice. It comes with no warranty.
