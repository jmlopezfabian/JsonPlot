# Dashboards

A JSON contract and a `DataFrame` make a whole Streamlit page: filters, KPIs,
charts, tables and text. Nothing in the contract is executed, and Streamlit is
the host, not something this replaces.

```python
from jsonplot.dashboard.streamlit import st_dashboard

st_dashboard(spec, df)          # draws it, or shows the errors
```

```bash
pip install 'jsonplot[streamlit]'
uv run streamlit run examples/dashboard_app.py     # reads examples/dashboard.json
```

![The example dashboard: four filters, three KPIs, a line chart and a bar chart](images/dashboard.png)

## The contract

```json
{
  "version": "1.0",
  "title": "Sales",
  "description": "Orders from January 2024 to June 2025.",
  "controls": [
    {"field": "region", "type": "multiselect", "label": "Region"},
    {"field": "date", "type": "date_range"}
  ],
  "columns": 2,
  "items": [
    {"kpi": {"field": "revenue", "agg": "sum", "label": "Revenue", "format": "compact", "prefix": "$"}},
    {"kpi": {"agg": "count", "label": "Orders"}},
    {"chart": {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum"},
     "width": 2, "ignores": ["region"]},
    {"table": {"columns": ["region", "revenue"], "limit": 20, "sort": "-revenue"}},
    {"text": "Figures are **gross**."}
  ]
}
```

| key | notes |
| --- | --- |
| `version` | `"1.0"`, optional |
| `title`, `description` | plain text |
| `controls` | filters, at most one per column |
| `columns` | grid width, 1 to 4 (default 1) |
| `items` | at least one; rows fill left to right |

### Controls

`{"field", "type", "label"?, "default"?}`

| type | column | `default` | no filter when |
| --- | --- | --- | --- |
| `multiselect` | any but datetime, up to 200 values | list of values | nothing, or everything, is picked |
| `select` | any but datetime, up to 200 values | one value | `(all)` |
| `search` | text | substring, case-insensitive | empty |
| `date_range` | datetime | `["2024-01-01", "2024-06-30"]` | it spans all the data |
| `number_range` | numeric | `[low, high]` | it spans all the data |

A default must exist in the data. A control that filters nothing keeps the rows
where its column is missing; once it narrows, those rows are left out. Options
and bounds come from the whole `DataFrame`: one control does not narrow another.

Date ranges are whole days, both ends included. A time zone aware column is
compared by its own wall-clock day. While only the first date of a range is
picked, the page keeps showing the last complete one.

### Items

Each item has exactly one of `kpi`, `chart`, `table` or `text`, plus `width`
(columns spanned) and `ignores` (fields of controls it does not follow; not on
`text`).

**`kpi`**: `field` (optional with `agg: "count"`), `agg` (`sum` by default, or
`mean`, `median`, `min`, `max`, `count`, `nunique`, `std`), `label`, `format`
(`number`, `compact` → `1.2k`, `percent` → 0.25 is `25.0%`), `decimals` (0–6),
`prefix`, `suffix`, and `filters` (the chart's `data.filters` objects, applied
on top of the controls).

**`chart`**: any [chart contract](CONTRACT.md), in any dialect. `output.path`
and `output.format` `svg`/`base64` are rejected: a dashboard shows charts and
writes nothing.

**`table`**: `title`, `columns` (all by default), `limit` (100 by default, at
most 10000), `sort` (`"revenue"` or `"-revenue"`; missing values last).

**`text`**: markdown. HTML is shown as text, and `$` is a dollar sign rather than
the start of a formula.

## Errors

As everywhere else, an option is honoured or rejected, and errors come back
together, each with `code`, `path`, `hint` and `did_you_mean`:

```text
COLUMN_NOT_FOUND  items[0].kpi.field                 did you mean 'revenue'?
COLUMN_NOT_FOUND  items[2].chart.encoding.x.field    did you mean 'region'?
```

`st_dashboard` returns `[]` or that list. A contract that does not fit the data
draws only its errors. `errors="raise"` raises `SpecErrorGroup`, and
`errors="silent"` draws nothing for what failed.

A selection is not an error. A tile with no rows says so. A chart that the
current selection makes undrawable for another reason shows that error in its
own tile, and the rest of the page stays.

## Placing it

```python
st_dashboard(spec, df, target=tab, key="sales", interactive=True)
```

`target` is any Streamlit container. `key` prefixes the widget keys; set it when
a page has several dashboards (without it they are numbered in drawing order).
`interactive=True` is passed to `jsonplot.streamlit.st_plot`, so charts are drawn
with Vega-Lite.

A series keeps its colour when a control removes the others: each takes the
palette slot it had on the unfiltered data.

## Without Streamlit

`jsonplot.dashboard` never imports it, so the same contract can be checked and
computed anywhere:

```python
from jsonplot.dashboard import (
    apply_controls, compute_kpi, compute_table, dashboard_contract,
    dashboard_schema, parse_dashboard, validate_dashboard,
)

validate_dashboard(spec, df)          # list[SpecError]; without df, no data checks
dashboard, errors = parse_dashboard(spec)
frames = apply_controls(spec, df, {"region": ["North"]})   # one per item, None for text
compute_kpi(dashboard.items[0].kpi, frames[0])
compute_table(dashboard.items[3].table, frames[3])

dashboard_contract(df)    # the briefing for an agent, chart briefing included
dashboard_schema()        # JSON Schema; `chart` is the canonical chart schema
```

## Limits

- Filters are independent of each other (no cascading options).
- One control per column; no `or` between controls.
- No KPI deltas or sparklines, tabs, sidebar placement or cross-filtering by
  clicking a chart.
- Every rerun validates and draws everything again; there is no caching.
- Interactive rendering has no form for some charts (`violin`, registered
  types); those tiles show the error.
- Markdown in `text` may link or load remote images. Treat a contract from an
  untrusted author accordingly.
- Keeping colours stable registers a temporary palette in
  `jsonplot.theme.palettes` for the duration of one draw.
