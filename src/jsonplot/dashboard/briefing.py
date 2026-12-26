"""The dashboard contract written out for an agent, and its JSON Schema.

Both are read from the live models. The chart half is the chart briefing and
the chart schema themselves, included rather than retold.
"""

from __future__ import annotations

import json
from typing import Any, get_args

import pandas as pd

from ..spec.briefing import contract
from ..spec.schema import json_schema
from .models import (
    ITEM_KINDS, MAX_COLUMNS, MAX_OPTIONS, Control, ControlType, Dashboard, Item, Kpi,
    Table,
)

#: A contract that answers the sentence; a test validates it on the example data.
EXAMPLE_REQUEST = "a sales dashboard by region and date: total revenue, a trend and the rows"
EXAMPLE = {
    "version": "1.0",
    "title": "Sales",
    "controls": [
        {"field": "region", "type": "multiselect", "label": "Region"},
        {"field": "date", "type": "date_range"},
    ],
    "columns": 2,
    "items": [
        {"kpi": {"field": "revenue", "agg": "sum", "label": "Revenue",
                 "format": "compact"}},
        {"kpi": {"agg": "count", "label": "Orders"}},
        {"chart": {"viz_type": "line", "x_axis": "date", "y_axis": "revenue",
                   "agg": "sum", "time_unit": "month", "group_by": "region"},
         "width": 2},
        {"table": {"columns": ["date", "region", "revenue"], "limit": 20,
                   "sort": "-revenue"}, "width": 2},
    ],
}

#: What each control type filters with, in one line.
_CONTROL_HELP = {
    "multiselect": "pick any number of values; none picked means no filter",
    "select": "pick one value, or all",
    "date_range": "start and end day, both included; datetime columns only",
    "number_range": "a slider; numeric columns only",
    "search": "case-insensitive substring; text columns only",
}


def dashboard_schema() -> dict:
    """The JSON Schema of a dashboard. `chart` is the canonical chart schema;
    the other chart dialects are accepted too."""
    schema = Dashboard.model_json_schema(mode="validation")
    chart = json_schema()
    definitions = schema.setdefault("$defs", {})
    definitions.update(chart.pop("$defs", {}))
    definitions["Chart"] = chart
    item = definitions["Item"]
    item["properties"]["chart"] = {"$ref": "#/$defs/Chart"}
    item["properties"]["kpi"] = {"$ref": "#/$defs/Kpi"}
    item["properties"]["table"] = {"$ref": "#/$defs/Table"}
    item["properties"]["text"] = {"type": "string"}
    item["oneOf"] = [{"required": [kind]} for kind in ITEM_KINDS]
    return schema


def _fields(model) -> list[str]:
    lines = ["| key | required | default | notes |", "| --- | --- | --- | --- |"]
    for name, info in model.model_fields.items():
        required = info.is_required()
        default = "" if required else f"`{info.get_default(call_default_factory=True)!r}`"
        values = ", ".join(f"`{v}`" for v in _literals(info.annotation))
        notes = " ".join(t for t in (values, info.description or "") if t)
        lines.append(f"| `{name}` | {'yes' if required else 'no'} | {default} | {notes} |")
    return lines


def _literals(annotation: Any) -> tuple:
    out: list = []
    for arg in get_args(annotation):
        out += [arg] if isinstance(arg, str) else list(_literals(arg))
    return tuple(out)


def dashboard_contract(df: pd.DataFrame | None = None, examples: int = 3) -> str:
    """Everything a model needs to write a dashboard contract for `df`."""
    lines = [
        "# The dashboard contract",
        "",
        "A **dashboard** is a JSON object describing a whole page: filters and tiles.",
        "No code is executed. Unknown keys are rejected with their path, and errors",
        "come back as a list, each with `code`, `path`, `message`, `hint` and",
        "`did_you_mean`; fix them and resend the whole object. A chart's columns",
        "are checked once its shape is right, so a second round can bring new errors.",
        "Answer with the JSON object and nothing else.",
        "",
        "## Top level",
        "",
        *_fields(Dashboard),
        "",
        f"`columns` is 1 to {MAX_COLUMNS}. Items fill rows left to right.",
        "",
        "## controls[]",
        "",
        *_fields(Control),
        "",
    ]
    lines += [f"- `{t}` — {_CONTROL_HELP[t]}." for t in get_args(ControlType)]
    lines += [
        "",
        f"`multiselect` and `select` offer at most {MAX_OPTIONS} distinct values. A",
        "`default` must exist in the data. A control that excludes nothing keeps rows",
        "with missing values; once it narrows, those rows are dropped.",
        "",
        "## items[] — exactly one of " + ", ".join(f"`{k}`" for k in ITEM_KINDS),
        "",
        *_fields(Item),
        "",
        "`text` is markdown (no HTML). `chart` is a chart contract, described below.",
        "",
        "### kpi",
        "",
        *_fields(Kpi),
        "",
        "`filters[]` are the chart `data.filters` objects (`field`, `op`, `value`).",
        "",
        "### table",
        "",
        *_fields(Table),
        "",
        "## A worked example",
        "",
        f"*\"{EXAMPLE_REQUEST}\"*",
        "",
        "```json",
        json.dumps(EXAMPLE, indent=2),
        "```",
        "",
        "---",
        "",
        "Everything below describes one `chart` item, not the whole answer. Inside a",
        "dashboard `output.path` and `output.format` `svg`/`base64` are rejected, and",
        "the controls already filter the data a chart receives.",
        "",
        str(contract(df, examples=examples)),
    ]
    return "\n".join(lines)
