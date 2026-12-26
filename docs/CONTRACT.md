# The visualization contract

## What you are producing

A **contract**: a JSON object that declares which column of an already-loaded
DataFrame goes in which visual channel. You are not writing plotting code, and
no code you write will be executed. The framework draws the figure.

Answer with the JSON object and nothing else. Unknown keys are rejected with
their exact path, so do not invent fields; every accepted key is listed below.

Backends installed here: `matplotlib`, `seaborn`.

## Shape

```json
{
  "viz_type": "bar",
  "backend": "matplotlib",
  "encoding": {
    "x": {
      "field": "<column>",
      "type": "nominal"
    },
    "y": {
      "field": "<column>",
      "type": "quantitative",
      "aggregate": "sum"
    }
  },
  "data": {
    "filters": [],
    "sort": null,
    "limit": null
  },
  "style": {
    "title": "<text>"
  },
  "output": {
    "format": "figure"
  }
}
```

Only `viz_type` and `encoding` are required; every other block has defaults. Note the `aggregate` on `y`: on a `bar` it is not optional (rule 5).
`version` is `1.0` and may be omitted; `backend` defaults to `matplotlib`; the `data`, `style` and `output` blocks are optional.
A channel may be written as a bare string — `"x": "region"` means
`{"field": "region"}`. `type` is inferred from the column dtype when omitted.

## Chart types

| viz_type | required | optional | aggregates | backends |
| --- | --- | --- | --- | --- |
| `bar` | `x`, `y` | `color`, `facet` | yes, over `y` | `matplotlib`, `seaborn` |
| `line` | `x`, `y` | `color`, `style`, `facet` | yes, over `y` | `matplotlib`, `seaborn` |
| `area` | `x`, `y` | `color`, `facet` | yes, over `y` | `matplotlib` |
| `scatter` | `x`, `y` | `color`, `size`, `style`, `facet` | no | `matplotlib`, `seaborn` |
| `hist` | `x` | `color`, `facet` | no | `matplotlib`, `seaborn` |
| `box` | `y` | `x`, `color`, `facet` | no | `matplotlib`, `seaborn` |
| `violin` | `y` | `x`, `color`, `facet` | no | `seaborn` |
| `heatmap` | `x`, `y`, `color` | `facet` | yes, over `color` | `matplotlib`, `seaborn` |

Aggregating types (`bar`, `line`, `area`, `heatmap`) need an `aggregate` on their measure — see rule 5. The others draw one mark per row.

What each one is for:

- `bar` — Grouped or stacked bars over a discrete axis.
- `line` — A continuous series; one line per color category.
- `area` — Like line, filled below the curve; supports stacking.
- `scatter` — One mark per row; no implicit aggregation.
- `hist` — Distribution of a quantitative field.
- `box` — Five-number summary per category.
- `violin` — Density per category. Requires the seaborn backend.
- `heatmap` — A grid of x by y cells, shaded by the value in `color`.

**Two measures in one chart** (a second y axis): the top-level `layers`, 1–3 entries over a `bar`, `line`, `area` base, matplotlib only, without `color`, `facet`, `style` or horizontal. Each is `{"viz_type": "line", "y": {"field": "<column>", "aggregate": "mean"}, "axis": "right"}`; `viz_type` is `bar`, `line`, `area`, `scatter` and `axis` `left`, `right` (default `left`).

## Channels

Roles: `x`, `y`, `color`, `size`, `style`, `facet`. Which ones a chart accepts is in the table above.

Accepted scale types per role, by chart type (a role not listed accepts any):

- `bar` — x: nominal/ordinal/temporal/quantitative; y: quantitative; color: nominal/ordinal/temporal; facet: nominal/ordinal/temporal
- `line` — y: quantitative; color: nominal/ordinal/temporal; style: nominal/ordinal/temporal; facet: nominal/ordinal/temporal
- `area` — y: quantitative; color: nominal/ordinal/temporal; facet: nominal/ordinal/temporal
- `scatter` — x: quantitative/temporal; y: quantitative; size: quantitative; color: quantitative/nominal/ordinal/temporal; style: nominal/ordinal/temporal; facet: nominal/ordinal/temporal
- `hist` — x: quantitative/temporal; color: nominal/ordinal/temporal; facet: nominal/ordinal/temporal
- `box` — x: nominal/ordinal; y: quantitative; color: nominal/ordinal/temporal; facet: nominal/ordinal/temporal
- `violin` — x: nominal/ordinal; y: quantitative; color: nominal/ordinal/temporal; facet: nominal/ordinal/temporal
- `heatmap` — x: nominal/ordinal/temporal/quantitative; y: nominal/ordinal/temporal/quantitative; color: quantitative; facet: nominal/ordinal/temporal

Keys inside a channel object:

- `field` — the column name. Required, except with `aggregate: "count"`.
- `type` — one of `quantitative`, `nominal`, `ordinal`, `temporal`.
- `aggregate` — one of `sum`, `mean`, `median`, `min`, `max`, `count`, `nunique`, `std`.
- `time_unit` — one of `day`, `week`, `month`, `quarter`, `year`; buckets a temporal field.
- `bin` — numbers only: `true`, an integer (max number of bins), `{"maxbins": 10}`, or `{"step": 5}` for a bin every 5 units.
- `scale` — one of `linear`, `log`, `symlog`; only on a quantitative `x` or `y`.
- `domain` — `[min, max]` of a number or date axis (`x` or `y`); either may be `null`. Bars, areas and histograms must keep 0 on `y`.
- `title` — axis or legend label for this channel.

Extra keys on specific roles: `color.scheme` (overrides `style.palette`; for a quantitative color, `blue` or a matplotlib colormap), `size.range` ([min, max] marker area in points²), `facet.columns` (0 = automatic grid), `facet.share_x`, `facet.share_y`.

## data — filtering, sorting, limiting

```json
{
  "data": {
    "filters": [
      {
        "field": "region",
        "op": "in",
        "value": [
          "North",
          "South"
        ]
      }
    ],
    "sort": "-y",
    "limit": 10
  }
}
```

- `filters[].op` — one of `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `in`, `not_in`, `between`, `contains`, `isnull`, `notnull`.
  `in`/`not_in` take a list; `between` takes `[min, max]`; `isnull`/`notnull` take no `value`.
- `sort` — an object with `by` (`"x"`, `"y"`, or a column name) and `order` (`asc`, `desc`), or the shorthand `"-y"` for descending by `y`.
- `limit` — keeps the first N categories of the `x` axis **after** sorting, each with all its series. Use it with `sort` for a top-N. It does not limit `color` or `facet`; use a filter for those.

## style — presentation

| key | values | default |
| --- | --- | --- |
| `title` | free text | `None` |
| `subtitle` | free text | `None` |
| `x_label` | free text | `None` |
| `y_label` | free text | `None` |
| `legend_title` | free text | `None` |
| `palette` | `default`, `muted`, `safe3` | `'default'` |
| `theme` | `clean`, `dark` | `'clean'` |
| `figsize` | [width, height] in inches | `(10.0, 6.0)` |
| `grid` | `none`, `x`, `y`, `both` | `'y'` |
| `legend` | `auto`, `right`, `top`, `none` | `'auto'` |
| `stacked` | `true` / `false` | `False` |
| `orientation` | `vertical`, `horizontal` | `'vertical'` |
| `annotate` | `true` / `false` | `False` |
| `reference_lines` | list of `{"axis": "x"/"y", "value": …, "label": …}` on a number or date axis | `None` |

An option a chart cannot honour is rejected, never ignored:

- `stacked` — `bar`, `area`, `hist` (a histogram with `color` always stacks). Stacked `bar` and `area` need `sum` or `count`: a stack of means has no meaning. The seaborn backend does not stack bars.
- `orientation: "horizontal"` — `bar`, `box`, `violin`; long category labels read better that way.
- `annotate` — `bar`, `line`, `area`, `heatmap`.

## output

- `format` — one of `figure`, `png`, `svg`, `base64`. Default `figure`.
- `dpi` — 150 by default.
- `path` — write the file here.
- `transparent` — draw on a transparent surface.

## The flat dialect

A shorter form is accepted and normalized into the shape above. Both are
equally valid; when a contract carries both, the canonical block wins.

```json
{
  "viz_type": "bar",
  "x_axis": "region",
  "y_axis": "revenue",
  "agg": "sum",
  "title": "Revenue by region"
}
```

| canonical path | accepted top-level keys |
| --- | --- |
| `encoding.x.field` | `x`, `x_axis`, `xaxis` |
| `encoding.y.field` | `y`, `y_axis`, `yaxis` |
| `encoding.color.field` | `color_by`, `group_by`, `hue`, `series` |
| `encoding.size.field` | `size_by` |
| `encoding.style.field` | `style_by` |
| `encoding.facet.field` | `facet`, `facet_by` |
| `encoding.y.aggregate` | `agg`, `aggregate`, `aggregation` |
| `encoding.x.time_unit` | `freq`, `time_unit` |
| `encoding.x.bin.maxbins` | `bins` |
| `data.filters` | `filters`, `where` |
| `data.sort` | `sort`, `sort_by` |
| `data.limit` | `limit`, `top_n` |

`viz_type` itself may be spelled `chart_type`, `kind`, `mark`, `plot_type`, `type`.

`viz_type` synonyms: `areachart` → `area`, `barh` → `bar`, `barplot` → `bar`, `bars` → `bar`, `boxplot` → `box`, `circle` → `scatter`, `column` → `bar`, `histogram` → `hist`, `histplot` → `hist`, `linechart` → `line`, `lineplot` → `line`, `point` → `scatter`, `points` → `scatter`, `rect` → `heatmap`, `scatterplot` → `scatter`, `square` → `scatter`, `tick` → `scatter`, `timeseries` → `line`, `trail` → `line`, `violinplot` → `violin`.

These `style` keys are also accepted at the top level: `title`, `subtitle`, `x_label`, `y_label`, `legend_title`, `palette`, `theme`, `figsize`, `grid`, `legend`, `stacked`, `orientation`, `annotate`, `reference_lines`. And these `output` keys: `dpi`, `path`, `transparent`, `format`.

## Vega-Lite spellings

If you know Vega-Lite, write it and it will be translated. The canonical
spec above is deliberately shaped like it — same `encoding`, same channel
roles, same field definitions — so most of a Vega-Lite chart already is a
valid contract.

Accepted, and what each becomes:

| Vega-Lite | here |
| --- | --- |
| `mark` (a string, or `{"type": ...}`) | `viz_type` |
| `"mark": "boxplot"` | `"viz_type": "box"` |
| `"mark": "circle"` | `"viz_type": "scatter"` |
| `"mark": "point"` | `"viz_type": "scatter"` |
| `"mark": "rect"` | `"viz_type": "heatmap"` |
| `"mark": "square"` | `"viz_type": "scatter"` |
| `"mark": "tick"` | `"viz_type": "scatter"` |
| `"mark": "trail"` | `"viz_type": "line"` |
| `encoding.column` | `encoding.facet` |
| `encoding.row` | `encoding.facet` |
| `encoding.shape` | `encoding.style` |
| `encoding.strokeDash` | `encoding.style` |
| `timeUnit` | `time_unit`; the `year…` forms map to the bucket they name |
| `"type": "Q"` / `"N"` / `"O"` / `"T"` | `quantitative`, `nominal`, `ordinal`, `temporal` |
| `average`, `distinct`, `stdev`, `stdevp` | `mean`, `nunique`, `std`, `std` |
| `scale: {"type": "log", "domain": […]}` | `scale: "log"`, `domain: […]` |
| `axis: {"title": …}`, `legend: {"title": …}` | the channel's `title` |
| a channel's `sort` (`"-y"`, `"descending"`, `{"field": …}`) | `data.sort` |
| a channel's `stack` (`true`, `"zero"`, `"none"`) | `style.stacked` |
| `width` and `height`, in pixels | `style.figsize`, in inches (at 100 px/inch) |
| `$schema` | dropped; it names a Vega-Lite version, and this is not one |

**Not accepted**, because there is no equivalent — each fails with a hint
pointing at the nearest thing that exists:

- `transform` — use aggregate, bin or time_unit on the channel, and data.filters, data.sort and data.limit for the rest
- `layer` — keep the first chart in viz_type/encoding and put the others in the top-level 'layers' list: [{"viz_type": "line", "y": {...}, "axis": "right"}]
- `hconcat` — one chart per contract; draw the second one separately
- `vconcat` — one chart per contract; draw the second one separately
- `concat` — one chart per contract; draw the second one separately
- `repeat` — use encoding.facet
- `params` — this framework draws static figures
- `selection` — this framework draws static figures
- `config` — use the style block
- `resolve` — use facet.share_x and facet.share_y
- `projection` — there are no map projections here

And `data` here is not Vega-Lite's `data`: the DataFrame is passed to the
renderer separately, so this block holds filters, sorting and limits only.

## Rules the validator enforces

1. Every `field` must be a column that exists in the DataFrame. This is the most common failure; use the column list verbatim, including its capitalization.
2. Unknown keys are rejected — the contract is closed, not a free-form object.
3. A channel needs `field` unless its `aggregate` is `count`.
4. `mean`, `median`, `std`, `sum` only apply to numeric columns; `count` and `nunique` work on anything.
5. **On a chart marked `aggregates` above, set the measure's `aggregate`.** The data is one row per record, so a category or a date appears many times and there is no single value to draw (on a `heatmap` the measure is `color`, not `y`). `sum` is the right default for amounts and counts of things, `mean` for rates, scores and ratios. The other types draw rows and must not aggregate (a `hist` may spell out `y: {"aggregate": "count"}`, which is what it draws anyway).
6. A channel's `type` must be one the chart accepts for that role (see the per-type list above).
7. `time_unit` needs a temporal column. `scale: log` needs every value drawn on that axis to be positive; use `symlog` when some are not.

Errors come back as objects with `code`, `path`, `message`, `hint` and
`did_you_mean`. When you receive them, fix the contract at `path` and
resend the whole contract — do not explain, do not apologize.

## A worked example

*"monthly revenue for North and South over the last six months"*

```json
{
  "viz_type": "line",
  "encoding": {
    "x": {
      "field": "date",
      "type": "temporal",
      "time_unit": "month"
    },
    "y": {
      "field": "revenue",
      "type": "quantitative",
      "aggregate": "sum"
    },
    "color": {
      "field": "region",
      "type": "nominal"
    }
  },
  "data": {
    "filters": [
      {
        "field": "region",
        "op": "in",
        "value": [
          "North",
          "South"
        ]
      }
    ],
    "sort": "-x",
    "limit": 6
  },
  "style": {
    "title": "Monthly revenue, North and South"
  }
}
```

`sort: "-x"` puts the latest month first, so `limit: 6` keeps the last six; a line is still drawn left to right.
