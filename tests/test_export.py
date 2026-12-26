"""The Vega-Lite output.

Two claims are checked. The data in the spec is the plot frame (and, where
matplotlib computes something while drawing, the same bins, box statistics and
stacks), and the result is a Vega-Lite document: it is validated against the
official JSON Schema whenever Altair, which bundles it, is installed.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.cbook import boxplot_stats

import jsonplot as jp
from jsonplot.binding.errors import Code, SpecErrorGroup
from jsonplot.cli import main
from jsonplot.export import MAX_MARKS, to_vega_lite
from jsonplot.export._values import labels_for

MONTH = {"field": "date", "time_unit": "month"}
REVENUE = {"field": "revenue", "aggregate": "sum"}
BAR = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum"}
LINE = {"viz_type": "line", "encoding": {"x": MONTH, "y": REVENUE,
                                         "color": "region"}}

CASES = {
    "bar": BAR,
    "grouped": {**BAR, "group_by": "channel", "annotate": True},
    "stacked_horizontal": {**BAR, "group_by": "channel", "stacked": True,
                           "orientation": "horizontal", "annotate": True,
                           "theme": "dark"},
    "log_bar": {"viz_type": "bar", "encoding": {
        "x": "region", "y": {**REVENUE, "scale": "log"}}},
    "line": {**LINE, "title": "T", "subtitle": "S", "annotate": True},
    "line_style": {"viz_type": "line", "encoding": {
        "x": MONTH, "y": {**REVENUE, "domain": [0, None]}, "style": "channel"},
        "reference_lines": [{"axis": "x", "value": "2024-06-01", "label": "l"},
                            {"value": 50000}]},
    "area": {"viz_type": "area", "encoding": {"x": MONTH, "y": REVENUE}},
    "stacked_area": {"viz_type": "area", "x_axis": "date", "y_axis": "revenue",
                     "agg": "sum", "time_unit": "quarter", "group_by": "channel",
                     "stacked": True, "annotate": True},
    "scatter": {"viz_type": "scatter", "x_axis": "price", "y_axis": "revenue",
                "group_by": "channel", "size_by": "units"},
    "scatter_ramp": {"viz_type": "scatter", "encoding": {
        "x": "price", "y": {"field": "revenue", "scale": "symlog"},
        "color": {"field": "satisfaction", "scheme": "viridis"},
        "style": "channel"}},
    "hist": {"viz_type": "hist", "x_axis": "satisfaction", "bins": 20},
    "hist_series": {"viz_type": "hist", "x_axis": "price", "group_by": "channel"},
    "hist_dates": {"viz_type": "hist", "x_axis": "date"},
    "hist_facets": {"viz_type": "hist", "encoding": {
        "x": "price", "facet": "region"},
        "reference_lines": [{"axis": "x", "value": 50}]},
    "box": {"viz_type": "box", "x_axis": "region", "y_axis": "price"},
    "box_series": {"viz_type": "box", "x_axis": "region", "y_axis": "revenue",
                   "group_by": "channel", "orientation": "horizontal"},
    "box_no_x": {"viz_type": "box", "y_axis": "price"},
    "heatmap": {"viz_type": "heatmap", "encoding": {
        "x": {"field": "date", "time_unit": "quarter"}, "y": "region",
        "color": REVENUE}, "annotate": True},
    "facets": {"viz_type": "line", "encoding": {
        "x": MONTH, "y": REVENUE, "color": "channel",
        "facet": {"field": "region", "columns": 2}}},
    "layers": {**BAR, "sort": "-y", "annotate": True, "layers": [
        {"viz_type": "bar", "axis": "right",
         "y": {"field": "units", "aggregate": "sum"}},
        {"viz_type": "line", "axis": "right",
         "y": {"field": "price", "aggregate": "mean"}}]},
    "layers_on_dates": {"viz_type": "area", "encoding": {"x": MONTH, "y": REVENUE},
                        "layers": [{"viz_type": "bar", "axis": "right", "y": {
                            "field": "units", "aggregate": "sum"}},
                            {"viz_type": "scatter", "y": {
                                "field": "revenue", "aggregate": "max"}}]},
    "seaborn": {**BAR, "backend": "seaborn", "group_by": "channel"},
}


def views(chart: dict):
    """Every unit view of a spec, with the data it draws."""
    def walk(node, data):
        data = node.get("data", {}).get("values", data)
        if "mark" in node:
            yield {**node, "rows": data}
        for child in node.get("layer", []) + node.get("concat", []):
            yield from walk(child, data)
    return list(walk(chart, None))


def only(chart: dict, mark: str) -> dict:
    return next(v for v in views(chart) if v["mark"]["type"] == mark)


@pytest.fixture(scope="module")
def validator():
    alt = pytest.importorskip("altair", reason="Altair bundles the schema")
    jsonschema = pytest.importorskip("jsonschema")
    path = next(Path(alt.__file__).parent.glob("vegalite/v*/schema/vega-lite-schema.json"))
    return jsonschema.Draft7Validator(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("spec", CASES.values(), ids=CASES)
def test_every_spec_is_valid_vega_lite(spec, df, validator):
    chart = json.loads(json.dumps(to_vega_lite(spec, df), allow_nan=False))
    errors = list(validator.iter_errors(chart))
    assert not errors, errors[0].message[:500]


@pytest.mark.parametrize("spec", CASES.values(), ids=CASES)
def test_vega_is_asked_to_compute_nothing(spec, df):
    """Filters, aggregates, bins, stacks and sorts happen once, in pandas."""
    def keys(node):
        if isinstance(node, dict):
            for key, value in node.items():
                yield key, value
                if key != "values":
                    yield from keys(value)
        elif isinstance(node, list):
            for item in node:
                yield from keys(item)

    for key, value in keys(to_vega_lite(spec, df)):
        assert key not in ("transform", "aggregate", "sort", "timeUnit")
        assert key != "bin" or value == "binned"
        assert key != "stack" or value is None


# --------------------------------------------------------------------------
# the data
# --------------------------------------------------------------------------


def test_bars_carry_the_plot_frame_in_its_order(df):
    spec = {**BAR, "sort": "-y", "limit": 3}
    frame = jp.build_frame(spec, df)
    view = only(to_vega_lite(spec, df), "bar")
    assert [r["x"] for r in view["rows"]] == list(frame["x"])
    assert [r["y"] for r in view["rows"]] == pytest.approx(list(frame["y"]))
    assert view["encoding"]["x"]["scale"]["domain"] == list(frame["x"])
    assert view["encoding"]["x"]["title"] == "region"
    assert view["encoding"]["y"]["title"] == "sum(revenue)"
    assert [t["field"] for t in view["encoding"]["tooltip"]] == ["x", "y"]


def test_grouped_bars_are_offset_in_series_order(df):
    view = only(to_vega_lite(CASES["grouped"], df), "bar")
    encoding = view["encoding"]
    domain = encoding["color"]["scale"]["domain"]
    assert encoding["xOffset"]["scale"]["domain"] == domain
    assert domain == list(dict.fromkeys(jp.build_frame(CASES["grouped"], df)["color"]))
    assert encoding["color"]["scale"]["range"] == ["#2a78d6", "#eb6834"]


def test_stacks_are_computed_and_horizontal_swaps_the_axes(df):
    spec = CASES["stacked_horizontal"]
    view = only(to_vega_lite(spec, df), "bar")
    encoding = view["encoding"]
    assert encoding["y"]["field"] == "x" and encoding["x"]["field"] == "_y1"
    assert encoding["x2"] == {"field": "_y0"}
    totals = jp.build_frame(spec, df).groupby("x")["y"].sum()
    for region, total in totals.items():
        parts = [r for r in view["rows"] if r["x"] == region]
        assert max(r["_y1"] for r in parts) == pytest.approx(total)
        assert parts[1]["_y0"] == pytest.approx(parts[0]["_y1"])


def test_lines_carry_dates_as_utc_milliseconds(df):
    view = only(to_vega_lite(LINE, df), "line")
    first = view["rows"][0]
    assert first["x"] == pd.Timestamp("2024-01-01").timestamp() * 1000
    assert first["x_label"] == "2024-01-01"
    assert view["encoding"]["x"]["type"] == "temporal"
    assert view["encoding"]["x"]["scale"]["type"] == "utc"
    assert len(view["rows"]) == len(jp.build_frame(LINE, df))


def test_a_timezone_is_converted_to_utc_as_matplotlib_does():
    df = pd.DataFrame({"t": pd.date_range("2024-01-01", periods=3, freq="h",
                                          tz="America/Mexico_City"), "v": [1, 2, 3]})
    view = only(to_vega_lite({"viz_type": "line", "x_axis": "t", "y_axis": "v"}, df),
                "line")
    assert view["rows"][0]["x_label"] == "2024-01-01 06:00:00"


def test_area_parts(df):
    plain = to_vega_lite(CASES["area"], df)
    assert [v["mark"]["type"] for v in views(plain)] == ["area", "line"]
    stacked = only(to_vega_lite(CASES["stacked_area"], df), "area")
    assert stacked["encoding"]["y"]["stack"] is None
    assert stacked["encoding"]["y2"] == {"field": "_y0"}


def test_scatter_sizes_shapes_and_ramp(df):
    view = only(to_vega_lite(CASES["scatter"], df), "point")
    assert len(view["rows"]) == len(df)
    areas = [r["_area"] for r in view["rows"]]
    assert (min(areas), max(areas)) == (20, 320)
    assert view["encoding"]["size"]["scale"] is None

    ramp = only(to_vega_lite(CASES["scatter_ramp"], df), "point")["encoding"]
    assert ramp["color"]["type"] == "quantitative"
    assert ramp["color"]["scale"]["domain"] == [df["satisfaction"].min(), 5.0]
    assert ramp["color"]["scale"]["range"][0] == "#440154"
    assert ramp["shape"]["scale"]["range"] == ["circle", "square"]
    assert ramp["y"]["scale"]["type"] == "symlog"


def test_histogram_bins_are_the_ones_matplotlib_draws(df):
    spec = CASES["hist"]
    view = only(to_vega_lite(spec, df), "bar")
    heights = {round(p.get_x(), 6): p.get_height()
               for p in jp.plot(spec, df).axes[0].patches if p.get_height()}
    assert {round(r["x0"], 6): r["count"] for r in view["rows"]} == heights
    assert view["encoding"]["x"]["bin"] == "binned"


def test_histogram_series_stack(df):
    rows = only(to_vega_lite(CASES["hist_series"], df), "bar")["rows"]
    assert sum(r["count"] for r in rows) == len(df)
    assert all(r["_y1"] - r["_y0"] == r["count"] for r in rows)


def test_histogram_of_dates(df):
    rows = only(to_vega_lite(CASES["hist_dates"], df), "bar")["rows"]
    assert rows[0]["x0"] == df["date"].min().timestamp() * 1000
    assert sum(r["count"] for r in rows) == len(df)


def test_box_statistics_are_matplotlibs(df):
    chart = to_vega_lite(CASES["box"], df)
    stats = only(chart, "bar")["rows"]
    for row in stats:
        ys = df.loc[df["region"] == row["x"], "price"].to_numpy()
        want = boxplot_stats(ys)[0]
        assert (row["low"], row["q1"], row["median"], row["q3"], row["high"]) == \
            pytest.approx((want["whislo"], want["q1"], want["med"], want["q3"],
                           want["whishi"]))
        fliers = [r["y"] for r in only(chart, "point")["rows"] if r["x"] == row["x"]]
        assert sorted(fliers) == pytest.approx(sorted(want["fliers"]))


def test_box_without_x_and_with_series(df):
    lone = only(to_vega_lite(CASES["box_no_x"], df), "bar")
    assert [r["x"] for r in lone["rows"]] == ["price"]
    sided = only(to_vega_lite(CASES["box_series"], df), "bar")["encoding"]
    assert sided["y"]["field"] == "x" and "yOffset" in sided


def test_heatmap_cells_order_and_ramp(df):
    chart = to_vega_lite(CASES["heatmap"], df)
    cells = only(chart, "rect")
    assert len(cells["rows"]) == 24
    assert cells["encoding"]["x"]["scale"]["domain"][0] == "2024-Q1"
    assert cells["encoding"]["y"]["scale"]["domain"] == sorted(df["region"].unique())
    text = [r for v in views(chart) if v["mark"]["type"] == "text" for r in v["rows"]]
    assert len(text) == 24


def test_facets_are_a_grid_of_views(df):
    chart = to_vega_lite(CASES["facets"], df)
    assert chart["columns"] == 2 and len(chart["concat"]) == 4
    assert chart["resolve"] == {"scale": {"x": "shared", "y": "shared"}}
    assert [v["title"]["text"] for v in chart["concat"]] == \
        list(dict.fromkeys(jp.build_frame(CASES["facets"], df)["facet"]))


def test_layers_with_a_right_axis(df):
    chart = to_vega_lite(CASES["layers"], df)
    assert chart["resolve"] == {"scale": {"y": "independent"}}
    names = ["sum(revenue) (left)", "sum(units) (right)", "mean(price) (right)"]
    bars = [v for v in views(chart) if v["mark"]["type"] == "bar"]
    assert [b["rows"][0]["_series"] for b in bars] == names[:2]
    assert bars[0]["encoding"]["color"]["scale"]["domain"] == names
    assert bars[0]["encoding"]["xOffset"]["scale"]["domain"] == names[:2]
    frame = jp.build_frame(CASES["layers"], df)
    right = frame[frame["layer"] == 1]
    assert [r["y"] for r in bars[1]["rows"]] == list(right["y"])


def test_layer_bars_on_dates_get_a_span(df):
    bar = only(to_vega_lite(CASES["layers_on_dates"], df), "bar")
    assert bar["encoding"]["x2"] == {"field": "_x1"}
    assert bar["encoding"]["y2"] == {"datum": 0}
    assert all(r["_x0"] < r["x"] < r["_x1"] for r in bar["rows"])


def test_reference_lines_and_domain(df):
    chart = to_vega_lite(CASES["line_style"], df)
    rules = [v for v in views(chart) if v["mark"]["type"] == "rule"]
    assert [list(v["encoding"]) for v in rules] == [["x"], ["y"]]
    assert rules[0]["rows"][0]["_at"] == pd.Timestamp("2024-06-01").timestamp() * 1000
    line = only(chart, "line")
    assert line["encoding"]["y"]["scale"]["domainMin"] == 0
    assert line["mark"]["clip"] is True


# --------------------------------------------------------------------------
# presentation
# --------------------------------------------------------------------------


def test_titles_labels_legend_and_size(df):
    chart = to_vega_lite({**CASES["grouped"], "title": "a.b[0]", "subtitle": "s",
                          "x_label": "Where", "legend": "right",
                          "legend_title": "Sold", "figsize": [5, 4]}, df)
    assert chart["title"] == {"text": "a.b[0]", "subtitle": "s"}
    assert (chart["width"], chart["height"]) == (360, 288)
    encoding = only(chart, "bar")["encoding"]
    assert encoding["x"]["title"] == "Where"
    assert encoding["color"]["legend"] == {"orient": "right"}
    assert encoding["color"]["title"] == "Sold"
    hidden = to_vega_lite({**CASES["grouped"], "legend": "none"}, df)
    assert only(hidden, "bar")["encoding"]["color"]["legend"] is None


def test_the_theme_and_transparency(df):
    dark = to_vega_lite({**BAR, "theme": "dark"}, df)
    assert dark["config"]["background"] == "#1a1a19"
    assert only(dark, "bar")["mark"]["color"] == "#3987e5"
    assert to_vega_lite(BAR, df)["config"]["background"] == "#ffffff"
    assert to_vega_lite(BAR, df, transparent=True)["config"]["background"] \
        == "transparent"


# --------------------------------------------------------------------------
# awkward data
# --------------------------------------------------------------------------


def test_missing_and_infinite_values_become_null_or_are_dropped():
    df = pd.DataFrame({"x": [1.0, 2.0, np.inf, 4.0], "y": [1.0, np.nan, 3.0, -np.inf],
                       "d": pd.to_datetime(["2024-01-01", None, "2024-01-03",
                                            "2024-01-04"])})
    for spec in ({"viz_type": "scatter", "x_axis": "x", "y_axis": "y"},
                 {"viz_type": "line", "x_axis": "d", "y_axis": "y"}):
        chart = to_vega_lite(spec, df)
        json.dumps(chart, allow_nan=False)


def test_numpy_and_nullable_values_are_plain_json():
    df = pd.DataFrame({"k": pd.array([1, 2, 3], dtype="Int64"),
                       "v": np.array([1, 2, 3], dtype=np.int32),
                       "a.b[0]": pd.Categorical(["p", "q", "r"])})
    for x in ("k", "a.b[0]"):
        chart = to_vega_lite({"viz_type": "bar", "x_axis": x, "y_axis": "v"}, df)
        json.dumps(chart, allow_nan=False)
    assert only(chart, "bar")["encoding"]["x"]["field"] == "x"


def test_long_and_look_alike_categories_stay_apart():
    names = ["a very long category name indeed, one", "a very long category name indeed, two"]
    df = pd.DataFrame({"k": names, "v": [1, 2]})
    domain = only(to_vega_lite({"viz_type": "bar", "x_axis": "k", "y_axis": "v"}, df),
                  "bar")["encoding"]["x"]["scale"]["domain"]
    assert domain == names
    # two values whose text is the same are still two categories
    assert list(labels_for([1, "1"], None).values()) == ["1", "1 ·"]


# --------------------------------------------------------------------------
# what is refused
# --------------------------------------------------------------------------


def _codes(exc) -> list:
    return [e.code for e in exc.value.errors]


def test_a_bad_contract_raises_the_usual_errors(df):
    with pytest.raises(SpecErrorGroup) as exc:
        to_vega_lite({**BAR, "x_axis": "regionn"}, df)
    assert _codes(exc) == [Code.COLUMN_NOT_FOUND]


def test_violin_is_refused(df):
    pytest.importorskip("seaborn")
    with pytest.raises(SpecErrorGroup) as exc:
        to_vega_lite({"viz_type": "violin", "backend": "seaborn", "y_axis": "price"}, df)
    assert _codes(exc) == [Code.RENDERER_NOT_FOUND]
    assert "plot()" in exc.value.errors[0].hint


def test_an_extension_is_refused_even_over_a_built_in_type(df):
    @jp.register("bar", "matplotlib")
    class Mine(jp.Renderer):
        def draw(self, ax, ctx):
            pass

    try:
        with pytest.raises(SpecErrorGroup) as exc:
            to_vega_lite(BAR, df)
        assert _codes(exc) == [Code.RENDERER_NOT_FOUND]
    finally:
        jp.unregister("bar", "matplotlib")
    assert to_vega_lite(BAR, df)


def test_the_payload_is_bounded(df):
    with pytest.raises(SpecErrorGroup) as exc:
        to_vega_lite(CASES["scatter"], df, max_marks=100)
    assert _codes(exc) == [Code.CARDINALITY_TOO_HIGH]
    with pytest.raises(SpecErrorGroup):
        to_vega_lite(CASES["box"], df, max_marks=20)  # outliers count
    assert to_vega_lite(CASES["hist"], df, max_marks=100)  # bins, not rows
    assert MAX_MARKS == 50_000


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------


def test_cli(df, tmp_path, capsys):
    spec, data, out = (tmp_path / n for n in ("c.json", "d.csv", "o.json"))
    df.to_csv(data, index=False)
    spec.write_text(json.dumps(LINE))
    assert main(["vega-lite", str(spec), str(data), "-o", str(out)]) == 0
    assert json.loads(out.read_text()) == to_vega_lite(LINE, df)

    capsys.readouterr()
    assert main(["vega-lite", str(spec), str(data)]) == 0
    assert json.loads(capsys.readouterr().out)["$schema"].endswith("v6.json")

    spec.write_text(json.dumps({**BAR, "x_axis": "nope"}))
    assert main(["vega-lite", str(spec), str(data)]) == 1
    assert Code.COLUMN_NOT_FOUND in capsys.readouterr().err


@pytest.mark.parametrize("smallest", [0.001, 1, 7, 1000])
def test_the_smallest_bar_on_a_log_axis_has_a_height(smallest):
    df = pd.DataFrame({"k": ["a", "b"], "v": [smallest, 20_000], "w": [smallest, 30_000]})
    y = {"field": "v", "scale": "log"}
    layers = [{"viz_type": "bar", "y": "w"}]
    for extra in ({}, {"layers": layers}):
        chart = to_vega_lite({"viz_type": "bar", "encoding": {"x": "k", "y": y}, **extra}, df)
        text = json.dumps(chart)
        rows = [r for r in _rows_with(chart, "_y0")]
        assert rows and all(0 < r["_y0"] < r["y"] for r in rows), text


def _rows_with(node, key):
    if isinstance(node, dict):
        if key in node:
            yield node
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            yield from _rows_with(item, key)


# --------------------------------------------------------------------------
# second review round
# --------------------------------------------------------------------------


def _all(node, key):
    """Every value stored under `key`, at any depth."""
    if isinstance(node, dict):
        if key in node:
            yield node[key]
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            yield from _all(item, key)


def _marks_of(chart, kind):
    return [layer for layer in _views_of(chart) if layer["mark"]["type"] == kind]


def _views_of(node):
    if isinstance(node, dict):
        if "mark" in node:
            yield node
        node = list(node.values())
    if isinstance(node, list):
        for item in node:
            yield from _views_of(item)


def test_bars_layered_over_a_line_start_at_zero():
    df = pd.DataFrame({"k": list("abc"), "v": [100, 105, 110], "w": [101, 103, 108]})
    chart = to_vega_lite({"viz_type": "line", "x_axis": "k", "y_axis": "v",
                          "layers": [{"viz_type": "bar", "y": "w"}]}, df)
    assert all(layer["encoding"]["y"]["scale"]["zero"] for layer in _views_of(chart))
    # and with air between them
    assert all(layer["encoding"]["x"]["scale"]["paddingInner"] for layer in _views_of(chart))


def test_a_stacked_area_on_a_log_axis_never_reaches_zero():
    df = pd.DataFrame({"x": [1, 1, 2, 2], "c": list("pqpq"), "v": [2, 30, 4, 50]})
    chart = to_vega_lite({"viz_type": "area", "stacked": True, "encoding": {
        "x": "x", "y": {"field": "v", "aggregate": "sum", "scale": "log"},
        "color": "c"}}, df)
    rows = list(_rows_with(chart, "_y0"))
    assert rows and all(0 < r["_y0"] < r["_y1"] for r in rows)


def test_log_bars_start_at_one_place_in_every_facet_and_layer():
    df = pd.DataFrame({"k": list("abab"), "f": list("ppqq"), "v": [2000, 5000, 3, 40]})
    y = {"field": "v", "scale": "log"}
    faceted = to_vega_lite({"viz_type": "bar", "encoding": {
        "x": "k", "y": y, "facet": "f"}}, df)
    wide = pd.DataFrame({"k": ["a", "b"], "v": [2000, 5000], "w": [3, 40]})
    layered = to_vega_lite({"viz_type": "bar", "encoding": {"x": "k", "y": y},
                            "layers": [{"viz_type": "bar", "y": "w"}]}, wide)
    for chart in (faceted, layered):
        assert {r["_y0"] for r in _rows_with(chart, "_y0")} == {1.0}


def test_a_histogram_widens_for_a_reference_line():
    df = pd.DataFrame({"v": np.arange(11.0)})
    lines = {"reference_lines": [{"axis": "x", "value": 15}]}
    chart = to_vega_lite({"viz_type": "hist", "encoding": {"x": "v"}, "style": lines}, df)
    [bars] = _marks_of(chart, "bar")
    scale = bars["encoding"]["x"]["scale"]
    assert scale["domainMin"] == 0 and scale["domainMax"] > 15


@pytest.mark.parametrize("extra", [{"stacked": True, "group_by": "c"}, {"group_by": "c"}])
def test_the_tooltip_of_an_area_is_on_its_points(extra):
    df = pd.DataFrame({"x": [1, 1, 2, 2], "c": list("pqpq"), "v": [2, 30, 4, 50]})
    chart = to_vega_lite({"viz_type": "area", "x_axis": "x", "y_axis": "v", **extra}, df)
    [area] = _marks_of(chart, "area")
    assert "tooltip" not in area["encoding"]
    assert any("tooltip" in layer["encoding"]
               for layer in _marks_of(chart, "point") + _marks_of(chart, "line"))


def test_labels_of_layered_bars_sit_at_their_middle():
    df = pd.DataFrame({"x": [1, 2, 3], "v": [5, 6, 7], "w": [1, 2, 3]})
    chart = to_vega_lite({"viz_type": "line", "x_axis": "x", "y_axis": "v",
                          "annotate": True, "layers": [{"viz_type": "bar", "y": "w"}]}, df)
    middles = [r["_xm"] for r in _rows_with(chart, "_x0")]
    assert middles[:3] == [1, 2, 3]
    fields = [t["encoding"]["x"]["field"] for t in _marks_of(chart, "text")]
    assert "_xm" in fields and "_x0" not in fields


def test_stacked_facets_name_the_facet_in_the_tooltip():
    df = pd.DataFrame({"k": list("aabb"), "c": list("pqpq"), "f": list("xxyy"),
                       "v": [1, 2, 3, 4]})
    chart = to_vega_lite({"viz_type": "bar", "stacked": True, "encoding": {
        "x": "k", "y": "v", "color": "c", "facet": "f"}}, df)
    assert {r["facet"] for r in _rows_with(chart, "_y0")} == {"x", "y"}


def test_small_ticks_are_not_written_as_millis():
    df = pd.DataFrame({"k": ["a", "b"], "v": [0.05, 50_000]})
    chart = to_vega_lite({"viz_type": "bar", "encoding": {
        "x": "k", "y": {"field": "v", "scale": "log"}}}, df)
    assert all("abs(datum.value) >= 1000 ?" in e for e in _all(chart, "labelExpr"))


def test_infinite_values_in_a_layered_chart_do_not_raise():
    df = pd.DataFrame({"x": [1, 2, np.inf], "v": [1.0, 2, 3], "w": [1, 2, 3]})
    bars = [{"viz_type": "bar", "y": "w"}]
    assert to_vega_lite({"viz_type": "line", "x_axis": "x", "y_axis": "v",
                         "layers": bars}, df)


def test_the_bins_of_large_values_are_told_apart():
    df = pd.DataFrame({"v": np.linspace(1_234_000, 1_235_000, 50)})
    chart = to_vega_lite({"viz_type": "hist", "encoding": {
        "x": {"field": "v", "bin": {"maxbins": 100}}}}, df)
    for text in _all(chart, "_bin"):
        low, high = text.split(" – ")
        assert low != high and "e+" not in text


@pytest.mark.parametrize("scale", ["log", "symlog"])
def test_a_reference_line_below_a_log_histogram_keeps_the_axis_valid(scale):
    df = pd.DataFrame({"v": np.geomspace(1, 1000, 30)})
    chart = to_vega_lite({"viz_type": "hist", "encoding": {"x": {"field": "v", "scale": scale}},
                          "style": {"reference_lines": [{"axis": "x", "value": 0.5}]}}, df)
    [bars] = _marks_of(chart, "bar")
    assert 0 < bars["encoding"]["x"]["scale"]["domainMin"] < 0.5 or scale == "symlog"
    assert -2 < bars["encoding"]["x"]["scale"]["domainMin"] < 0.5


def test_the_log_floor_is_read_once_per_view(monkeypatch):
    from jsonplot.export import _marks

    calls = []
    floor_of = _marks._floor_of
    monkeypatch.setattr(_marks, "_floor_of", lambda c: calls.append(1) or floor_of(c))
    df = pd.DataFrame({"x": np.repeat(range(200), 2), "c": list("pq") * 200, "v": 5})
    to_vega_lite({"viz_type": "area", "stacked": True, "encoding": {
        "x": "x", "y": {"field": "v", "scale": "log"}, "color": "c"}}, df)
    assert len(calls) == 1


@pytest.mark.parametrize("line", [None, 0.5, 2000])
def test_a_log_histogram_whose_first_bin_starts_at_zero(line):
    df = pd.DataFrame({"v": np.geomspace(1, 1000, 30)})
    lines = [{"axis": "x", "value": line}] if line else None
    chart = to_vega_lite({"viz_type": "hist", "encoding": {
        "x": {"field": "v", "scale": "log", "bin": {"step": 100}}},
        "style": {"reference_lines": lines}}, df)
    json.dumps(chart, allow_nan=False)
    [bars] = _marks_of(chart, "bar")
    scale = bars["encoding"]["x"]["scale"]
    assert 0 < scale["domainMin"] <= 1 and scale["domainMax"] >= (line or 1000)
    assert all(r["x0"] > 0 for r in _rows_with(chart, "x0"))
