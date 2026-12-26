# Interactive charts

The same contract can come out as a [Vega-Lite](https://vega.github.io/vega-lite/)
spec, with the data inline: tooltips in a browser, a notebook or a Streamlit app,
and no matplotlib figure involved.

```python
import json
from jsonplot.export import to_vega_lite

chart = to_vega_lite(spec, df)          # a dict
json.dumps(chart)                       # hand it to vega-embed
```

```bash
jsonplot vega-lite contract.json data.csv -o chart.json
```

```python
import jsonplot.streamlit as jps

jps.st_plot(spec, df, interactive=True)
```

![A line chart with a tooltip giving the date, revenue and region under the pointer](images/tooltip.png)

## The same numbers as the image

Filters, `time_unit`, aggregation, `sort` and `limit` run where they always do,
and the spec carries their result. So do the things matplotlib computes while
drawing: histogram bin edges, box quartiles, whiskers and outliers, stacked
baselines, marker areas and the order of a heatmap. The spec asks Vega for no
transform, aggregate, bin, stack or sort. `build_frame(spec, df)` is still the
way to check what will be drawn.

## What is carried

| Chart | In Vega-Lite |
|---|---|
| `bar` | grouped, stacked, horizontal, annotated, log |
| `line` | series, `style` as dash patterns, annotated |
| `area` | overlapping or stacked, annotated |
| `scatter` | `size`, `style` as shapes, categorical or continuous `color` |
| `hist` | the same bins, series stacked, numbers or dates |
| `box` | quartiles, whiskers, outliers, series side by side, horizontal |
| `heatmap` | the same order and color ramp, annotated |

`facet`, `layers` (with a right axis), `reference_lines`, `domain`, `log` and
`symlog` scales, titles, labels, legend placement, palettes, themes, `grid` and
`figsize` (72 pixels per inch) apply to all the types that accept them. Of
`output`, only `transparent` applies.

## What is refused

A `SpecErrorGroup`, with the usual codes, rather than an approximation:

| Case | Code |
|---|---|
| `violin` | `RENDERER_NOT_FOUND` |
| a chart type or renderer registered by an extension | `RENDERER_NOT_FOUND` |
| more than 50,000 marks | `CARDINALITY_TOO_HIGH` |

The limit counts rows of inline data: one per point of a scatter, but one per
bin of a histogram, and one per box plus its outliers. `max_marks=` changes it.

## Dates

A date travels as milliseconds since 1970 on a UTC scale, so the browser's
timezone cannot move it: a date without a timezone is shown as written, and one
with a timezone is converted to UTC, as matplotlib does.

## How it differs from the image

The data is the same. The drawing is Vega's:

- tick positions, date formats, fonts, spacing and automatic axis limits differ;
  lines and areas run to the edges of the plot;
- with facets, every view writes its own axis titles, and the grid of views has
  a fixed size;
- `color` and `style` have a legend each, not one entry per combination;
- a line over categories sorted by value is drawn left to right, while
  matplotlib joins the points in the order of the category values;
- a log axis may start elsewhere, which changes how long its bars look;
- the labels of stacked parts have no background chip, and a long label is cut
  by the renderer's own width limit, with the full text still in the data;
- the `seaborn` backend produces the same spec as `matplotlib`.

The spec names the Vega-Lite 6 schema, the version current Streamlit bundles. It
uses nothing newer than Vega-Lite 5.
