"""Defects found while other features were being built on top of the core."""

from __future__ import annotations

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
