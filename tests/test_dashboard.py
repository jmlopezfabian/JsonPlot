"""The dashboard contract: the pure core on data, and the page under `AppTest`."""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from jsonplot.binding.errors import Code, SpecErrorGroup
from jsonplot.dashboard import (
    Kpi, Table, apply_controls, compute_kpi, compute_table, dashboard_contract,
    dashboard_schema, format_value, parse_dashboard, validate_dashboard,
)
from jsonplot.dashboard.briefing import EXAMPLE

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def frame() -> pd.DataFrame:
    return pd.DataFrame({
        "region": ["North", "North", "South", "East", None],
        "date": pd.to_datetime(["2024-01-01 09:00", "2024-01-31 23:00", "2024-02-01 00:00",
                                "2024-03-05 12:00", None]),
        "revenue": [10.0, 20.0, 30.0, 40.0, 50.0],
        "units": [1.0, 2.0, 3.0, np.nan, 5.0],
    })


def board(*items, controls=(), **top) -> dict:
    return {"controls": list(controls), "items": list(items) or [REVENUE], **top}


REVENUE = {"kpi": {"field": "revenue", "label": "Revenue"}}
REGION = {"field": "region", "type": "multiselect"}
BAR = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum"}


def totals(spec, df, values=None):
    return [f["revenue"].sum() for f in apply_controls(spec, df, values) if f is not None]


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------


def test_the_examples_are_valid(df):
    assert validate_dashboard(EXAMPLE, df) == []
    assert validate_dashboard((EXAMPLES / "dashboard.json").read_text(), df) == []


def test_every_error_comes_back_at_once_with_its_path():
    spec = board(
        {"kpi": {"field": "revenu"}, "colour": 1},
        {"chart": {**BAR, "x_axis": "regio"}, "width": 3, "ignores": ["regio"]},
        {"table": {"columns": ["region", "nope"], "limit": 0}},
        {"kpi": {"field": "region", "agg": "sum"}},
        {"text": "a", "table": {}},
        controls=[{"field": "rev", "type": "slider"}, {"field": "region", "type": "date_range"}],
        columns=2, theme="dark",
    )
    errors = validate_dashboard(spec, frame())
    paths = {e.path: e for e in errors}
    assert {"theme", "controls[0].type", "controls[1].type", "items[0].colour",
            "items[0].kpi.field", "items[1].chart.encoding.x.field", "items[1].width",
            "items[1].ignores[0]", "items[2].table.columns[1]", "items[2].table.limit",
            "items[3].kpi.agg", "items[4]"} <= set(paths)
    assert paths["items[1].chart.encoding.x.field"].did_you_mean == ["region"]
    assert paths["items[1].ignores[0]"].did_you_mean == ["region"]
    json.dumps([e.to_dict() for e in errors])


@pytest.mark.parametrize("control, code", [
    ({**REGION, "default": ["Nrth"]}, Code.INVALID_VALUE),
    ({**REGION, "default": "North"}, Code.INVALID_VALUE),
    ({"field": "region", "type": "select", "default": "West"}, Code.INVALID_VALUE),
    ({"field": "date", "type": "date_range", "default": ["2023-01-01", "2024-02-01"]},
     Code.INVALID_VALUE),
    ({"field": "date", "type": "date_range", "default": ["2024-02-01"]}, Code.INVALID_VALUE),
    ({"field": "revenue", "type": "number_range", "default": [30, 20]}, Code.INVALID_VALUE),
    ({"field": "region", "type": "search", "default": "zzz"}, Code.INVALID_VALUE),
    ({"field": "revenue", "type": "search"}, Code.TYPE_MISMATCH),
    ({"field": "date", "type": "multiselect"}, Code.TYPE_MISMATCH),
    ({"field": "region", "type": "number_range"}, Code.TYPE_MISMATCH),
])
def test_controls_are_checked_against_the_data(control, code):
    errors = validate_dashboard(board(controls=[control]), frame())
    assert [e.code for e in errors] == [code]
    assert errors[0].path.startswith("controls[0].")


def test_high_cardinality_is_refused_in_favour_of_search():
    df = pd.DataFrame({"id": [f"c{i}" for i in range(500)], "revenue": 1.0})
    [error] = validate_dashboard(board(controls=[{"field": "id", "type": "select"}]), df)
    assert error.code == Code.CARDINALITY_TOO_HIGH and "search" in error.hint
    assert validate_dashboard(board(controls=[{"field": "id", "type": "search"}]), df) == []


@pytest.mark.parametrize("extra, path", [
    ({"path": "out.png"}, "items[0].chart.output.path"),
    ({"output": {"path": "out.png"}}, "items[0].chart.output.path"),
    ({"format": "svg"}, "items[0].chart.output.format"),
])
def test_a_chart_in_a_dashboard_writes_no_files(extra, path):
    spec = board({"chart": {**BAR, **extra}})
    assert [e.path for e in validate_dashboard(spec, frame())] == [path]
    assert [e.path for e in parse_dashboard(spec)[1]] == [path]


def test_shape_only_validation_and_bad_json():
    assert validate_dashboard(board(controls=[{"field": "nope", "type": "select"}])) == []
    assert validate_dashboard("{")[0].code == Code.INVALID_JSON
    assert validate_dashboard({"items": []})[0].path == "items"
    assert validate_dashboard(board(version="2.0"))[0].code == Code.UNSUPPORTED_VERSION


def test_invalid_values_are_refused():
    spec = board(controls=[REGION])
    with pytest.raises(SpecErrorGroup) as info:
        apply_controls(spec, frame(), {"region": ["West"], "nope": 1})
    assert {e.path for e in info.value.errors} == {"values.region[0]", "values.nope"}


# --------------------------------------------------------------------------
# filtering
# --------------------------------------------------------------------------


@pytest.mark.parametrize("control, value, expected", [
    (REGION, [], 150),                                   # nothing picked: no filter
    (REGION, ["North", "South", "East"], 150),           # everything picked: nulls stay
    (REGION, ["North"], 30),
    ({"field": "region", "type": "select"}, None, 150),
    ({"field": "region", "type": "select"}, "South", 30),
    ({"field": "region", "type": "search"}, "", 150),
    ({"field": "region", "type": "search"}, "OR", 30),
    ({"field": "date", "type": "date_range"}, None, 150),
    ({"field": "date", "type": "date_range"}, ("2024-01-01", "2024-03-05"), 150),
    ({"field": "date", "type": "date_range"}, ("2024-01-31", "2024-01-31"), 20),
    ({"field": "date", "type": "date_range"}, ("2024-02-01",), 150),   # half picked
    ({"field": "units", "type": "number_range"}, None, 150),
    ({"field": "units", "type": "number_range"}, (1, 5), 150),         # NaN kept
    ({"field": "units", "type": "number_range"}, (2, 5), 100),
    ({"field": "units", "type": "number_range"}, (1, 2), 30),
])
def test_control_values(control, value, expected):
    values = None if value is None else {control["field"]: value}
    assert totals(board(controls=[control]), frame(), values) == [expected]


def test_time_zones_filter_by_their_own_calendar_day():
    df = pd.DataFrame({"at": pd.to_datetime(["2024-01-01 23:30", "2024-01-02 00:30"])
                       .tz_localize("America/Mexico_City"), "revenue": [1.0, 2.0]})
    spec = board(controls=[{"field": "at", "type": "date_range"}])
    assert totals(spec, df, {"at": ("2024-01-01", "2024-01-01")}) == [1.0]


def test_defaults_ignores_and_item_filters():
    spec = board(
        REVENUE,
        {**REVENUE, "ignores": ["region"]},
        {"kpi": {"field": "revenue", "filters": [{"field": "units", "op": "gt", "value": 1}]}},
        {"text": "hi"},
        controls=[{**REGION, "default": ["North"]}],
    )
    frames = apply_controls(spec, frame())
    assert [None if f is None else f["revenue"].sum() for f in frames] == [30, 150, 20, None]


# --------------------------------------------------------------------------
# KPI and table
# --------------------------------------------------------------------------


def test_kpis():
    df = frame()
    assert compute_kpi(Kpi(field="revenue"), df) == 150
    assert compute_kpi(Kpi(agg="count"), df) == 5
    assert compute_kpi(Kpi(field="region", agg="nunique"), df) == 3
    assert compute_kpi(Kpi(field="revenue"), df.iloc[:0]) is None
    assert compute_kpi(Kpi(field="units"), df.iloc[[3]]) is None      # not a sum of 0
    assert compute_kpi(Kpi(field="revenue", agg="std"), df.iloc[:1]) is None


@pytest.mark.parametrize("kpi, value, text", [
    ({}, 1234567, "1,234,567"),
    ({}, 1234.5, "1,234.50"),
    ({"format": "compact"}, 999, "999"),
    ({"format": "compact"}, 999_999, "1.0M"),
    ({"format": "compact", "prefix": "$"}, -1500, "-$1.5k"),
    ({"format": "percent"}, 0.256, "25.6%"),
    ({"decimals": 0, "suffix": " u"}, 2.4, "2 u"),
    ({}, -0.001, "0.00"),
    ({}, None, "—"),
])
def test_format(kpi, value, text):
    assert format_value(Kpi(field="x", **kpi), value) == text


def test_table_sorts_limits_and_selects():
    out = compute_table(Table(columns=["revenue", "units"], sort="-units", limit=4), frame())
    assert list(out.columns) == ["revenue", "units"]
    assert out["revenue"].tolist() == [50, 30, 20, 10]


# --------------------------------------------------------------------------
# schema, briefing, purity
# --------------------------------------------------------------------------


def test_schema_and_briefing_follow_the_models(df):
    import jsonplot as jp
    from jsonplot.dashboard.models import Dashboard, Kpi as KpiModel

    schema = dashboard_schema()
    assert set(schema["properties"]) == set(Dashboard.model_fields)
    assert "viz_type" in schema["$defs"]["Chart"]["properties"]
    refs = [r.split("/")[-1] for r in _refs(schema)]
    assert set(refs) <= set(schema["$defs"])

    text = dashboard_contract(df)
    assert jp.contract(df) in text
    for name in [*Dashboard.model_fields, *KpiModel.model_fields]:
        assert f"`{name}`" in text


def _refs(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield from [value] if key == "$ref" else _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def test_the_core_does_not_import_streamlit():
    code = "import sys, jsonplot.dashboard; assert 'streamlit' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_series_keep_their_colour_when_a_neighbour_is_filtered_out(df):
    from jsonplot.dashboard.colors import stable_colors
    from jsonplot.render.base import RenderContext
    from jsonplot.api import resolve
    from jsonplot.theme import palettes
    from jsonplot.transform.pipeline import build_plot_frame

    chart = {**BAR, "group_by": "channel", "x_axis": "region"}

    def colours(contract, data):
        bound = resolve(contract, data)
        return RenderContext.build(bound, build_plot_frame(bound), "light").colors

    before = set(palettes.PALETTES)
    online = df[df["channel"] == "Online"]
    with stable_colors(chart, df, online) as contract:
        assert colours(contract, online)["Online"] == colours(chart, df)["Online"]
        assert set(palettes.PALETTES) != before
    assert set(palettes.PALETTES) == before


# --------------------------------------------------------------------------
# the page
# --------------------------------------------------------------------------

st = pytest.importorskip("streamlit", reason="the Streamlit adapter is an extra")

from streamlit.testing.v1 import AppTest  # noqa: E402


def _script(spec, extra="", errors="show", times=1):
    return f"""
import json, sys
sys.path.insert(0, {str(EXAMPLES)!r})
import streamlit as st
from sample_data import sales
from jsonplot.dashboard.streamlit import st_dashboard
df = sales(300)
{extra}
spec = json.loads({json.dumps(spec)!r})
for _ in range({times}):
    st.session_state["errors"] = st_dashboard(spec, df, errors={errors!r})
"""


def run(spec, **kw) -> AppTest:
    at = AppTest.from_string(_script(spec, **kw), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def values(at):
    return [m.value for m in at.metric]


FULL = {
    "title": "Sales $",
    "columns": 2,
    "controls": [
        {"field": "region", "type": "multiselect"},
        {"field": "channel", "type": "select"},
        {"field": "date", "type": "date_range"},
        {"field": "units", "type": "number_range"},
    ],
    "items": [
        {"kpi": {"agg": "count", "label": "Orders"}},
        {"kpi": {"agg": "count", "label": "All"},
         "ignores": ["region", "channel", "date", "units"]},
        {"chart": {**BAR, "group_by": "channel"}},
        {"table": {"columns": ["region", "revenue"], "limit": 5}},
        {"text": "costs $5 and $6 <b>x</b>"},
    ],
}


def test_driving_the_controls_changes_the_kpis():
    at = run(FULL)
    assert values(at) == ["300", "300"]
    assert not at.info and not at.error
    assert at.title[0].value == "Sales \\$"
    assert [m.value for m in at.markdown][-1] == "costs \\$5 and \\$6 <b>x</b>"
    assert not at.markdown[-1].proto.allow_html

    at.multiselect[0].set_value(["North"]).run()
    north = int(values(at)[0])
    assert 0 < north < 300 and values(at)[1] == "300"

    at.selectbox[0].set_value("Online").run()
    online = int(values(at)[0])
    assert 0 < online < north

    at.selectbox[0].set_value(None).run()
    at.slider[0].set_range(1, 10).run()
    assert 0 < int(values(at)[0]) < north

    at.slider[0].set_range(1, 39).run()
    assert int(values(at)[0]) == north
    at.multiselect[0].set_value([]).run()
    assert values(at) == ["300", "300"]
    assert not at.exception


def test_a_half_picked_range_keeps_the_last_complete_one():
    at = run(FULL)
    at.date_input[0].set_value((dt.date(2024, 2, 1), dt.date(2024, 3, 1))).run()
    narrowed = values(at)[0]
    assert narrowed != "300"
    at.date_input[0].set_value((dt.date(2024, 5, 1),)).run()
    assert not at.exception and values(at)[0] == narrowed
    assert any("end date" in c.value for c in at.caption)


def test_an_empty_selection_shows_empty_states_not_errors():
    at = run(FULL)
    at.date_input[0].set_value((dt.date(2024, 2, 1), dt.date(2024, 2, 1))).run()
    at.slider[0].set_range(1, 1).run()
    assert not at.exception and not at.error
    assert values(at)[0] == "—"
    assert len(at.info) == 2  # the chart and the table
    assert at.session_state["errors"] == []


def test_a_chart_the_selection_breaks_fails_only_its_own_tile():
    spec = board(
        {"chart": {"viz_type": "bar", "x_axis": "region", "y_axis": "margin",
                   "agg": "sum", "y": {"field": "margin"}}},
        {"kpi": {"agg": "count"}},
        controls=[{"field": "channel", "type": "select"}])
    spec["items"][0]["chart"] = {
        "viz_type": "scatter",
        "encoding": {"x": {"field": "units"},
                     "y": {"field": "margin", "scale": "log"}}}
    extra = "df['margin'] = df['channel'].map({'Store': 1.0, 'Online': -1.0})"
    # valid on nothing: the full data has negatives
    at = run(spec, extra=extra)
    assert "items[0].chart.encoding.y.scale" in at.error[0].value

    ok = "df['margin'] = 1.0\ndf.loc[df.index[0], 'margin'] = 2.0"
    assert not run(spec, extra=ok).error


def test_contract_errors_are_shown_and_returned():
    at = run(board({"kpi": {"field": "nope"}}, REVENUE))
    assert "items[0].kpi.field" in at.error[0].value
    assert not at.metric
    assert [e.path for e in at.session_state["errors"]] == ["items[0].kpi.field"]

    silent = run(board({"kpi": {"field": "nope"}}), errors="silent")
    assert not silent.error and silent.session_state["errors"]

    raised = AppTest.from_string(
        _script(board({"kpi": {"field": "nope"}}), errors="raise")).run()
    assert raised.exception


def test_two_dashboards_on_a_page_do_not_share_widgets():
    at = run(board({"kpi": {"agg": "count"}}, controls=[REGION]), times=2)
    assert len(at.multiselect) == 2
    at.multiselect[1].set_value(["North"]).run()
    assert not at.exception
    assert values(at)[0] == "300" and values(at)[1] != "300"


def test_the_example_app_runs():
    at = AppTest.from_file(str(EXAMPLES / "dashboard_app.py"), default_timeout=90).run()
    assert not at.exception and not at.error
    assert len(at.metric) == 3


def test_defaults_apply_once_and_the_viewers_choice_survives_reruns():
    spec = board({"kpi": {"agg": "count"}}, controls=[
        {"field": "region", "type": "multiselect", "default": ["North"]},
        {"field": "channel", "type": "select", "default": "Online"},
        {"field": "date", "type": "date_range", "default": ["2024-02-01", "2024-12-31"]},
        {"field": "units", "type": "number_range", "default": [5, 30]},
    ])
    at = run(spec)
    first = values(at)
    at.run()
    at.run()
    assert values(at) == first and first != ["300"]

    at.multiselect[0].set_value(["South"]).run()
    at.selectbox[0].set_value(None).run()
    at.slider[0].set_range(1, 39).run()
    at.date_input[0].set_value((dt.date(2024, 1, 3), dt.date(2025, 6, 30))).run()
    at.run()
    assert at.multiselect[0].value == ["South"]
    assert at.selectbox[0].value is None
    assert at.slider[0].value == (1, 39)
    assert not at.exception
    south = run(board({"kpi": {"agg": "count"}},
                      controls=[{**REGION, "default": ["South"]}]))
    assert values(at) == values(south)


def test_data_that_changes_under_a_selection_does_not_break_the_page():
    spec = board({"kpi": {"agg": "count"}}, controls=[
        REGION, {"field": "channel", "type": "select"},
        {"field": "units", "type": "number_range"},
        {"field": "date", "type": "date_range"}])
    shrink = ("if st.session_state.get('shrunk'):\n"
              "    df = df[(df.region == 'South') & (df.channel == 'Store') & (df.units < 9)"
              " & (df.date < '2024-06-01')]")
    at = run(spec, extra=shrink)
    at.multiselect[0].set_value(["North"]).run()
    at.selectbox[0].set_value("Online").run()
    at.slider[0].set_range(10, 30).run()
    at.session_state["shrunk"] = True
    at.run()
    assert not at.exception and not at.error


def test_interactive_is_passed_on_only_when_asked_for(monkeypatch, df):
    import jsonplot.dashboard.streamlit as jpd

    seen = []
    monkeypatch.setattr(jpd, "st_plot", lambda spec, frame, **kw: seen.append(kw) or [])
    jpd.st_dashboard(board({"chart": BAR}), df)
    jpd.st_dashboard(board({"chart": BAR}), df, interactive=True)
    assert "interactive" not in seen[0] and seen[1]["interactive"] is True


def test_interactive_charts_render_and_follow_the_controls():
    spec = board({"chart": {**BAR, "group_by": "channel"}}, {"chart": BAR},
                 controls=[{"field": "channel", "type": "select", "default": "Online"}])
    script = _script(spec, times=2).replace("errors='show')", "errors='show', interactive=True)")
    at = AppTest.from_string(script, default_timeout=60).run()
    assert not at.exception and not at.error
    # the second name is the one older versions of AppTest use
    charts = at.get("vega_lite_chart") or at.get("arrow_vega_lite_chart")
    assert len(charts) == 4


# --------------------------------------------------------------------------
# second review round
# --------------------------------------------------------------------------


@pytest.mark.parametrize("columns, width", [(2, "3"), ("2", 3), (2, 3.0)])
def test_a_size_that_is_not_an_integer_is_refused(df, columns, width):
    spec = {"columns": columns, "items": [{"text": "a", "width": width}]}
    assert validate_dashboard(spec, df)


@pytest.mark.parametrize("control", [{"field": "date", "type": "date_range"},
                                     {"field": "units", "type": "number_range"}])
def test_a_range_nobody_narrowed_follows_the_data(control):
    spec = board({"kpi": {"agg": "count"}}, controls=[control])
    part = ("if not st.session_state.get('grown'):\n"
            "    df = df[(df.units < 20) & (df.date < '2024-03-01')]")
    at = run(spec, extra=part)
    assert int(values(at)[0]) < 300
    at.session_state["grown"] = True
    at.run()
    assert not at.exception and values(at) == ["300"]


def test_a_range_the_viewer_narrowed_is_kept_when_the_data_grows():
    spec = board({"kpi": {"agg": "count"}},
                 controls=[{"field": "units", "type": "number_range"}])
    at = run(spec, extra="if not st.session_state.get('grown'):\n"
                         "    df = df[df.units < 20]")
    at.slider[0].set_range(5, 10).run()
    at.session_state["grown"] = True
    at.run()
    assert at.slider[0].value == (5, 10)


def test_dates_the_viewer_narrowed_are_kept_when_the_data_grows():
    spec = board({"kpi": {"agg": "count"}},
                 controls=[{"field": "date", "type": "date_range"}])
    at = run(spec, extra="if not st.session_state.get('grown'):\n"
                         "    df = df[df.date < '2024-03-01']")
    picked = (dt.date(2024, 1, 10), dt.date(2024, 1, 20))
    at.date_input[0].set_value(picked).run()
    shown = values(at)
    at.session_state["grown"] = True
    at.run()
    assert at.date_input[0].value == picked and values(at) == shown


def test_the_extremes_of_an_ordered_categorical_follow_its_order():
    sizes = pd.Categorical(["med", "high", "low"], ["low", "med", "high"], ordered=True)
    frame = pd.DataFrame({"size": sizes})
    assert compute_kpi(Kpi(field="size", agg="min"), frame) == "low"
    assert compute_kpi(Kpi(field="size", agg="max"), frame) == "high"


def test_a_table_sorts_when_the_index_shares_the_columns_name():
    frame = pd.DataFrame({"d": [1, 3, 2]}).set_index("d", drop=False)
    assert list(compute_table(Table(sort="-d"), frame)["d"]) == [3, 2, 1]


@pytest.mark.parametrize("kpi", [{"agg": "Count"}, {"field": "region", "agg": "cnt"}])
def test_a_mistyped_aggregate_is_one_error(df, kpi):
    assert len(validate_dashboard(board({"kpi": kpi}), df)) == 1


@pytest.mark.parametrize("text, shown", [
    ("# of orders", "\\# of orders"), ("- a", "\\- a"), ("+ a", "\\+ a"),
    ("1. a", "1\\. a"), ("---", "\\---"), ("-5 to 3.5", "-5 to 3.5"), ("a # b", "a # b")])
def test_text_is_not_read_as_a_block(text, shown):
    from jsonplot.dashboard.streamlit import escape

    assert escape(text) == shown


@pytest.mark.parametrize("value, decimals, text", [
    (999_600, 0, "1M"), (999_960, 3, "999.960k"), (999_960, 1, "1.0M"), (1500, None, "1.5k")])
def test_a_compact_number_picks_its_unit_after_rounding(value, decimals, text):
    assert format_value(Kpi(agg="count", format="compact", decimals=decimals), value) == text


def test_an_end_left_at_the_limit_follows_the_data():
    spec = board({"kpi": {"agg": "count"}},
                 controls=[{"field": "units", "type": "number_range"}])
    at = run(spec, extra="if not st.session_state.get('grown'):\n"
                         "    df = df[df.units < 20]")
    at.slider[0].set_range(5, 19).run()
    at.session_state["grown"] = True
    at.run()
    assert at.slider[0].value == (5, 39)


def test_a_float_handle_a_hair_short_of_the_end_follows_the_data():
    spec = board({"kpi": {"agg": "count"}},
                 controls=[{"field": "w", "type": "number_range"}])
    grow = ("df['w'] = df.units + 0.13\n"
            "if not st.session_state.get('grown'):\n    df = df[df.units < 20]")
    at = run(spec, extra=grow)
    at.slider[0].set_range(5.0, 19.1299999).run()
    at.session_state["grown"] = True
    at.run()
    assert at.slider[0].value == (5.0, 39.13)


def test_a_select_with_no_choice_reads_all():
    at = run(board({"kpi": {"agg": "count"}},
                   controls=[{"field": "region", "type": "select"}]))
    assert at.selectbox[0].proto.placeholder == "(all)"


def test_a_narrow_choice_survives_data_a_thousand_times_wider():
    spec = board({"kpi": {"agg": "count"}},
                 controls=[{"field": "w", "type": "number_range"}])
    at = run(spec, extra="df['w'] = df.units / 39.0\n"
                         "if st.session_state.get('grown'):\n    df.loc[0, 'w'] = 10000.0")
    at.slider[0].set_range(0.3, 0.6).run()
    at.session_state["grown"] = True
    at.run()
    assert at.slider[0].value == (0.3, 0.6)
