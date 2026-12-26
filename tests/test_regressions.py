"""Defects found while other features were being built on top of the core."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

import jsonplot as jp
from jsonplot import cli


def _line(df, **extra):
    fig = jp.plot({"viz_type": "line", "x_axis": "k", "y_axis": "v",
                   "agg": "sum", **extra}, df)
    return list(fig.axes[0].lines[0].get_xdata())


def test_a_sorted_categorical_line_runs_left_to_right():
    df = pd.DataFrame({"k": ["a", "b", "c"], "v": [1, 3, 2]})
    assert _line(df, sort="-y") == [0, 1, 2]


@pytest.mark.parametrize("viz", ["bar", "line", "area"])
def test_a_column_mixing_text_and_numbers_draws(viz):
    df = pd.DataFrame({"k": ["a", 1, "b", 2], "v": [1, 2, 3, 4]})
    spec = {"viz_type": viz, "x_axis": "k", "y_axis": "v", "agg": "sum"}
    assert jp.validate(spec, df) == []
    assert jp.plot(spec, df, output="png")


def test_dollars_are_text_and_log_ticks_are_still_math():
    df = pd.DataFrame({"k": ["$a$", "b"], "v": [10, 10_000]})
    title = "price ($) vs $\\frac ($)"
    fig = jp.plot({"viz_type": "bar", "title": title,
                   "encoding": {"x": "k", "y": {"field": "v", "scale": "log"}}}, df)
    fig.canvas.draw()
    assert not fig._suptitle.get_parse_math()
    assert not any(t.get_parse_math() for t in fig.axes[0].get_xticklabels())
    assert all(t.get_parse_math() for t in fig.axes[0].get_yticklabels())


def test_one_late_value_that_is_not_a_date_is_not_erased(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("d\n" + "2024-01-01\n" * 300 + "pending\n")
    assert cli._read_data(str(path))["d"].iloc[-1] == "pending"


# --------------------------------------------------------------------------
# first review round
# --------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["matplotlib", "seaborn"])
def test_an_open_domain_does_not_freeze_at_the_first_facet(backend):
    df = pd.DataFrame({"x": [1, 2, 1, 2], "v": [5, 10, 500, 1000], "f": list("aabb")})
    fig = jp.plot({"viz_type": "line", "backend": backend, "encoding": {
        "x": "x", "y": {"field": "v", "domain": [0, None]}, "facet": "f"}}, df)
    for ax in fig.axes[:2]:
        low, high = ax.get_ylim()
        assert low == 0 and high >= 1000


@pytest.mark.parametrize("facets", [2, 3])
def test_horizontal_bars_keep_the_first_category_on_top(facets):
    df = pd.DataFrame([{"k": k, "v": v, "f": f} for f in range(facets)
                       for k, v in (("a", 3), ("b", 2))]).astype({"f": str})
    fig = jp.plot({"viz_type": "bar", "orientation": "horizontal",
                   "encoding": {"x": "k", "y": "v", "facet": "f"}}, df)
    assert all(ax.yaxis.get_inverted() for ax in fig.axes[:facets])


def test_a_heatmap_keeps_the_order_of_a_categorical():
    days = ["Mon", "Tue", "Wed", "Thu", "Fri"]
    df = pd.DataFrame({"day": pd.Categorical(days, days, ordered=True),
                       "h": ["am"] * 5, "v": range(5)})
    fig = jp.plot({"viz_type": "heatmap",
                   "encoding": {"x": "h", "y": "day", "color": "v"}}, df)
    assert [t.get_text() for t in fig.axes[0].get_yticklabels()] == days


def test_a_heatmap_draws_a_column_mixing_text_and_numbers():
    df = pd.DataFrame({"k": ["a", 1], "h": ["x", "y"], "v": [1, 2]})
    spec = {"viz_type": "heatmap", "encoding": {"x": "k", "y": "h", "color": "v"}}
    assert jp.validate(spec, df) == []
    assert jp.plot(spec, df, output="png")


def test_seaborn_labels_dates_from_every_facet():
    df = pd.DataFrame({"d": pd.to_datetime(["2024-01-01", "2024-02-01", "2024-03-01",
                                            "2024-01-01", "2024-03-01"]),
                       "f": ["n", "n", "n", "s", "s"], "v": [1, 2, 3, 4, 5]})
    fig = jp.plot({"viz_type": "bar", "backend": "seaborn", "encoding": {
        "x": {"field": "d", "time_unit": "month"},
        "y": {"field": "v", "aggregate": "sum"}, "facet": "f"}}, df)
    for ax in fig.axes[:2]:
        assert [t.get_text() for t in ax.get_xticklabels()] == [
            "2024-01", "2024-02", "2024-03"]


@pytest.mark.parametrize("stacked", [False, True])
def test_two_times_on_one_day_stay_two_series(stacked):
    df = pd.DataFrame({"k": ["a", "b"] * 2, "v": [1, 2, 3, 4],
                       "t": pd.to_datetime(["2024-01-01 00:00"] * 2
                                           + ["2024-01-01 12:00"] * 2)})
    spec = {"viz_type": "bar", "encoding": {"x": "k", "y": "v", "color": "t"},
            "style": {"stacked": stacked}}
    assert jp.validate(spec, df) == []
    assert len(jp.plot(spec, df).axes[0].containers) == 2


@pytest.mark.parametrize("text, rows", [("C++", 1), ("a.b", 1), ("(", 1)])
def test_contains_is_plain_text(text, rows):
    df = pd.DataFrame({"k": ["c++", "a.b", "axb", "f(x"], "v": [1, 2, 3, 4]})
    spec = {"viz_type": "bar", "x_axis": "k", "y_axis": "v",
            "filters": [{"field": "k", "op": "contains", "value": text}]}
    assert jp.validate(spec, df) == []
    assert len(jp.build_frame(spec, df)) == rows


def test_facet_columns_stop_at_the_number_of_facets():
    df = pd.DataFrame({"k": ["a", "b"], "v": [1, 2], "f": ["x", "y"]})
    fig = jp.plot({"viz_type": "bar", "encoding": {
        "x": "k", "y": "v", "facet": {"field": "f", "columns": 40}}}, df)
    assert len(fig.axes) == 2


@pytest.mark.parametrize("extra", [{"sort": "descending"}, {"stack": True}])
def test_a_layer_reports_what_it_cannot_do(extra):
    df = pd.DataFrame({"k": ["a", "b"], "v": [1, 2], "c": [3, 4]})
    spec = {"viz_type": "bar", "x_axis": "k", "y_axis": "v", "layers": [
        {"viz_type": "line", "y": {"field": "c", **extra}}]}
    assert jp.validate(spec, df)


def test_a_column_of_lists_is_described_and_refused():
    df = pd.DataFrame({"id": ["a", "b"], "n": [1, 2], "tags": [["x"], ["y"]]})
    assert "tags" in str(jp.describe_dataframe(df))
    assert "tags" in jp.contract(df)
    for spec in ({"viz_type": "bar", "x_axis": "tags", "y_axis": "n"},
                 {"viz_type": "scatter", "x_axis": "n", "y_axis": "n", "color": "tags"}):
        assert jp.validate(spec, df)


# --------------------------------------------------------------------------
# second review round
# --------------------------------------------------------------------------


def test_period_columns_are_dates():
    days = pd.date_range("2024-01-01", periods=60)
    df = pd.DataFrame({"p": days.to_period("D"), "v": range(60)})
    y = {"field": "v", "aggregate": "sum"}
    for x in ({"field": "p", "time_unit": "month"},
              {"field": "p", "domain": ["2024-01-10", "2024-02-10"]}):
        spec = {"viz_type": "line", "encoding": {"x": x, "y": y}}
        assert jp.validate(spec, df) == []
        assert jp.plot(spec, df, output="png")


def test_the_rows_of_a_nested_column_can_be_counted():
    df = pd.DataFrame({"k": ["a", "a", "b"], "tags": [["x"], ["y"], []]})
    spec = {"viz_type": "bar", "encoding": {
        "x": "k", "y": {"field": "tags", "aggregate": "count"}}}
    assert jp.validate(spec, df) == []
    assert list(jp.build_frame(spec, df)["y"]) == [2, 1]


@pytest.mark.parametrize("viz", ["heatmap", "bar", "line"])
def test_a_missing_value_in_a_nullable_column_draws(viz):
    df = pd.DataFrame({"x": ["a", "b", "a", "b"], "k": ["n", "n", "s", "s"],
                       "v": pd.array([1, 2, 3, None], dtype="Int64")})
    measure = {"field": "v", "aggregate": "max"}
    encoding = ({"x": "x", "y": "k", "color": measure} if viz == "heatmap"
                else {"x": "x", "y": measure, "color": "k"})
    spec = {"viz_type": viz, "encoding": encoding}
    assert jp.validate(spec, df) == []
    assert jp.plot(spec, df, output="png")


def test_asking_for_bytes_writes_no_file(tmp_path):
    df = pd.DataFrame({"k": ["a"], "v": [1]})
    path = tmp_path / "chart.png"
    spec = {"viz_type": "bar", "x_axis": "k", "y_axis": "v",
            "output": {"path": str(path)}}
    assert jp.plot(spec, df, output="base64")
    assert not path.exists()
    jp.plot(spec, df)
    assert path.exists()


def test_a_stacked_area_covers_only_its_facets_dates():
    a, b = pd.date_range("2023-01-01", periods=3), pd.date_range("2024-01-01", periods=3)
    df = pd.DataFrame([{"d": d, "f": f, "s": s, "v": 1}
                       for f, days in (("a", a), ("b", b)) for d in days for s in "pq"])
    fig = jp.plot({"viz_type": "area", "stacked": True, "encoding": {
        "x": "d", "y": "v", "color": "s", "facet": "f"}}, df)
    for ax, days in zip(fig.axes, (a, b)):
        xs = ax.collections[0].get_paths()[0].vertices[:, 0]
        assert xs.max() - xs.min() == (days[-1] - days[0]).days


def test_a_bin_step_keeps_the_smallest_value():
    df = pd.DataFrame({"p": [0.85, 0.85, 0.9, 1.0, 1.02, 1.1]})
    x = {"field": "p", "bin": {"step": 0.05}}
    fig = jp.plot({"viz_type": "hist", "encoding": {"x": x}}, df)
    assert sum(patch.get_height() for patch in fig.axes[0].patches) == 6
    pf = jp.build_frame({"viz_type": "bar", "encoding": {
        "x": x, "y": {"aggregate": "count"}}}, df)
    assert pf["y"].sum() == 6


def test_bins_are_labelled_at_their_middle():
    df = pd.DataFrame({"p": [0, 5, 15, 25]})
    pf = jp.build_frame({"viz_type": "bar", "encoding": {
        "x": {"field": "p", "bin": {"step": 10}}, "y": {"aggregate": "count"}}}, df)
    assert list(pf["x"]) == [5, 15, 25]


@pytest.mark.parametrize("backend", ["matplotlib", "seaborn"])
def test_a_style_has_one_dash_in_every_facet(backend):
    df = pd.DataFrame([{"x": x, "v": x, "f": f, "s": s}
                       for f, styles in (("a", "pq"), ("b", "q")) for s in styles
                       for x in (1, 2)])
    fig = jp.plot({"viz_type": "line", "backend": backend, "encoding": {
        "x": "x", "y": "v", "style": "s", "facet": "f"}}, df)
    first, second = ([ln for ln in ax.lines if len(ln.get_xdata())] for ax in fig.axes[:2])
    assert first[1]._dash_pattern == second[0]._dash_pattern
    assert first[0]._dash_pattern != second[0]._dash_pattern


@pytest.mark.parametrize("sort", ["-x", {"encoding": "x", "order": "descending"}])
def test_a_vega_lite_horizontal_bar_sorts_by_its_measure(sort):
    df = pd.DataFrame({"k": list("abc"), "v": [2, 3, 1]})
    spec = {"mark": "bar", "encoding": {
        "y": {"field": "k", "type": "nominal", "sort": sort},
        "x": {"field": "v", "type": "quantitative"}}}
    assert list(jp.build_frame(spec, df)["x"]) == ["b", "a", "c"]


def test_a_vega_lite_horizontal_bar_sorts_by_its_category():
    df = pd.DataFrame({"k": list("abc"), "v": [2, 3, 1]})
    spec = {"mark": "bar", "encoding": {
        "y": {"field": "k", "type": "nominal", "sort": "descending"},
        "x": {"field": "v", "type": "quantitative"}}}
    assert list(jp.build_frame(spec, df)["x"]) == ["c", "b", "a"]


def test_a_date_filter_works_on_a_column_with_a_time_zone():
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=4, tz="UTC"),
                       "v": range(4)})
    spec = {"viz_type": "line", "x_axis": "d", "y_axis": "v",
            "filters": [{"field": "d", "op": "gte", "value": "2024-01-03"}]}
    assert jp.validate(spec, df) == []
    assert len(jp.build_frame(spec, df)) == 2


def test_the_tool_definition_names_the_themes_and_palettes():
    text = jp.tool_definition()["description"]
    assert "`dark`" in text and "`safe3`" in text


def test_large_bins_are_told_apart_on_the_axis():
    df = pd.DataFrame({"p": [1_234_001, 1_234_002, 1_234_003.5]})
    fig = jp.plot({"viz_type": "bar", "encoding": {
        "x": {"field": "p", "bin": {"step": 1}}, "y": {"aggregate": "count"}}}, df)
    labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert len(set(labels)) == len(labels) > 1
    assert not any("e" in label for label in labels)


def test_one_long_cell_does_not_fill_the_prompt():
    df = pd.DataFrame({"note": ["x" * 50_000], "v": [1]})
    assert len(jp.contract(df)) < len(jp.contract()) + 1000


# --------------------------------------------------------------------------
# third review round
# --------------------------------------------------------------------------


@pytest.mark.parametrize("own", [{"sort_by": "x"}, {"sort": "x"},
                                 {"data": {"sort": {"by": "x"}}}])
def test_the_contracts_own_sort_wins_over_a_channels(own):
    df = pd.DataFrame({"k": list("bca"), "v": [2, 3, 1]})
    for channel in ("-y", "descending", {"encoding": "y", "order": "descending"}):
        spec = {"mark": "bar", **own, "encoding": {
            "x": {"field": "k", "type": "nominal", "sort": channel},
            "y": {"field": "v", "type": "quantitative"}}}
        assert list(jp.build_frame(spec, df)["x"]) == ["a", "b", "c"]


def test_a_date_filter_on_a_day_without_a_midnight():
    days = pd.date_range("2024-09-07 12:00", periods=3, tz="America/Santiago")
    df = pd.DataFrame({"d": days, "v": range(3)})
    spec = {"viz_type": "line", "x_axis": "d", "y_axis": "v",
            "filters": [{"field": "d", "op": "gte", "value": "2024-09-08"}]}
    assert jp.validate(spec, df) == []
    assert len(jp.build_frame(spec, df)) == 2


def test_a_period_matches_a_date_inside_it():
    df = pd.DataFrame({"p": pd.period_range("2024-01", periods=4, freq="M"), "v": range(4)})
    spec = {"viz_type": "line", "x_axis": "p", "y_axis": "v",
            "filters": [{"field": "p", "op": "gte", "value": "2024-02-15"}]}
    assert jp.validate(spec, df) == []
    assert len(jp.build_frame(spec, df)) == 3


@pytest.mark.parametrize("op, value, rows", [
    ("eq", "2024-02-15", 1), ("ne", "2024-02-15", 3), ("in", ["2024-02-01"], 1),
    ("not_in", ["2024-02-01"], 3), ("contains", "2024-02-01", 1),
    ("gte", pd.Timestamp("2024-02-15"), 3), ("between", ["2024-02-10", "2024-03-10"], 2)])
def test_every_filter_reads_a_period(op, value, rows):
    df = pd.DataFrame({"p": pd.period_range("2024-01", periods=4, freq="M"), "v": range(4)})
    spec = {"viz_type": "line", "x_axis": "p", "y_axis": "v",
            "filters": [{"field": "p", "op": op, "value": value}]}
    assert jp.validate(spec, df) == []
    assert len(jp.build_frame(spec, df)) == rows


@pytest.mark.parametrize("op, rows", [("eq", 1), ("ne", 2)])
def test_equality_on_a_day_without_a_midnight(op, rows):
    days = pd.to_datetime(["2024-09-07 12:00", "2024-09-08 01:00", "2024-09-09 12:00"])
    df = pd.DataFrame({"d": days.tz_localize("America/Santiago"), "v": range(3)})
    spec = {"viz_type": "line", "x_axis": "d", "y_axis": "v",
            "filters": [{"field": "d", "op": op, "value": "2024-09-08"}]}
    assert jp.validate(spec, df) == []
    assert len(jp.build_frame(spec, df)) == rows


def test_the_callers_contract_is_left_as_it_was():
    df = pd.DataFrame({"k": ["a", "b"], "v": [1, 2]})
    spec = {"mark": "bar", "data": {"filters": []}, "style": {"title": "t"}, "encoding": {
        "x": {"field": "k", "type": "nominal", "sort": "-y"},
        "y": {"field": "v", "type": "quantitative", "stack": True}}}
    before = copy.deepcopy(spec)
    jp.validate(spec, df)
    assert spec == before
