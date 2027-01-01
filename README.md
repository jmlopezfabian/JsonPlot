# JsonPlot

<!-- mcp-name: io.github.jmlopezfabian/jsonplot -->

[![PyPI version](https://img.shields.io/pypi/v/jsonplot)](https://pypi.org/project/jsonplot/)
[![Python versions](https://img.shields.io/pypi/pyversions/jsonplot)](https://pypi.org/project/jsonplot/)
[![Tests](https://github.com/jmlopezfabian/JsonPlot/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/jmlopezfabian/JsonPlot/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/pypi/l/jsonplot)](https://github.com/jmlopezfabian/JsonPlot/blob/main/LICENSE)
[![JsonPlot on Glama](https://glama.ai/mcp/servers/jmlopezfabian/JsonPlot/badges/score.svg)](https://glama.ai/mcp/servers/jmlopezfabian/JsonPlot)

**Let an LLM chart your DataFrame without executing the code it writes.** The
model writes a JSON contract; JsonPlot validates it against your data and draws
it with matplotlib, in your own Python process.

![A request, the model's JSON contract, the validation error with its hint, the corrected contract and the chart](https://raw.githubusercontent.com/jmlopezfabian/JsonPlot/main/docs/images/repair_loop.gif)

- **No `exec`, nothing to sandbox.** The model produces data, not a program.
- **Checked before it is drawn.** A bad column or a missing aggregate comes back
  as `code`, `path`, `hint` and `did_you_mean`, which the model can act on.
- **For Python apps and agents:** pandas in, a matplotlib figure out, with
  Streamlit and MCP adapters.

**[Documentation](https://jmlopezfabian.github.io/JsonPlot/)** · [gallery](https://jmlopezfabian.github.io/JsonPlot/gallery/) · [agents](https://jmlopezfabian.github.io/JsonPlot/agents/) · [the contract](https://jmlopezfabian.github.io/JsonPlot/CONTRACT/)

## Install

```bash
pip install jsonplot                                # matplotlib only
pip install "jsonplot[seaborn,streamlit,mcp]"       # with the optional extras
```

## Quickstart

```python
import pandas as pd
import jsonplot as jp

df = pd.DataFrame({
    "region": ["North", "South", "East", "Central"],
    "revenue": [652_000, 487_000, 412_000, 390_000],
})
spec = {
    "viz_type": "bar",
    "x_axis": "region",
    "y_axis": "revenue",
    "agg": "sum",
    "title": "Revenue by region",
}
fig = jp.plot(spec, df)
fig.savefig("chart.png")

# a wrong contract is a list of errors, and nothing is drawn
for error in jp.validate({**spec, "y_axis": "revenu"}, df):
    print(error.code, error.path, error.did_you_mean)
# COLUMN_NOT_FOUND encoding.y.field ['revenue']
```

![Bar chart of revenue by region, drawn from the contract above](https://raw.githubusercontent.com/jmlopezfabian/JsonPlot/main/docs/images/hero.png)

## With a model: prompt, validate, repair

`jp.contract(df)` is the system prompt: the chart types, the rules and this
DataFrame's columns (names, types and a few example values). It is generated from
the code that runs, so it does not go stale. `call_model` below is your own call
to any LLM; it returns the model's JSON.

```python
from jsonplot import agent

prompt = jp.contract(df)
spec = call_model(prompt, "Revenue by region")

def fix(spec, errors):
    return call_model(prompt, f"{spec}\nfailed with {errors}\nReturn the corrected contract.")

result = agent.repair(spec, df, fix=fix)   # at most 2 calls to fix
result.figure if result.ok else result.report()
```

`jp.tool_definition()` gives the same contract for tool calling, and `repair` can
also
[show the drawn chart to a vision model](https://jmlopezfabian.github.io/JsonPlot/agents/#4-let-it-see-the-chart)
to fix overlapping labels.

A valid contract can still be the wrong chart. In
[our eval](https://jmlopezfabian.github.io/JsonPlot/evals/), giving a local 7B
model (`qwen2.5:7b-instruct`) the generated contract instead of just the column
names took it from 28 to 79 of 144 requests drawn as asked: much better, not
solved.

## In Streamlit

```python
import jsonplot.streamlit as jps

jps.st_plot(spec, df)                     # draws it, or shows the errors
jps.st_plot(spec, df, interactive=True)   # Vega-Lite, with tooltips
```

`st_dashboard` makes a whole page (filters, KPIs, charts, tables) from one JSON
object. See [Streamlit](https://jmlopezfabian.github.io/JsonPlot/streamlit/),
[dashboards](https://jmlopezfabian.github.io/JsonPlot/dashboard/) and
[interactive charts](https://jmlopezfabian.github.io/JsonPlot/interactive/).

## MCP server

Any MCP client can chart local CSV, Parquet and JSON files, inside the
directories you allow:

```bash
uv tool install "jsonplot[mcp]"
claude mcp add jsonplot -- jsonplot-mcp --root /absolute/path/to/data
```

[Tools, options and limits](https://jmlopezfabian.github.io/JsonPlot/mcp/).

## What it draws

[![Nine charts: grouped bars, lines, stacked area, scatter, histogram, box plot, heatmap, violin, and bars with a line on a second axis](https://raw.githubusercontent.com/jmlopezfabian/JsonPlot/main/docs/images/chart_types.png)](https://jmlopezfabian.github.io/JsonPlot/gallery/)

Bar, line, area, scatter, histogram, box, violin (seaborn) and heatmap, with
color, size, style and facet channels, aggregation, filters, sorting and a second
axis. Vega-Lite spelling is [accepted too](https://jmlopezfabian.github.io/JsonPlot/quickstart/#three-dialects-one-meaning),
there is a [command line](https://jmlopezfabian.github.io/JsonPlot/cli/), and you can
[register your own chart types](https://jmlopezfabian.github.io/JsonPlot/architecture/#core-and-backends).
What a contract asks for is drawn or rejected with a hint, never silently ignored.

## Contributing

`uv sync && uv run pytest`. More in
[Architecture](https://jmlopezfabian.github.io/JsonPlot/architecture/#working-on-it);
there is also a [Pydantic AI notebook](https://jmlopezfabian.github.io/JsonPlot/notebook/).

## License

MIT, see [LICENSE](https://github.com/jmlopezfabian/JsonPlot/blob/main/LICENSE).
