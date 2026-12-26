"""Every option in a contract is honoured or rejected, never silently ignored.

Each test here started as a contract that `validate` accepted and that then drew
something other than what it said.
"""

import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import jsonplot as jp
from jsonplot.binding.errors import Code
from jsonplot.spec import briefing

BAR = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum"}
SERIES = {**BAR, "group_by": "channel"}


def paths(spec, df):
    return [(e.code, e.path) for e in jp.validate(spec, df)]


def rejected(spec, df, path, code=Code.INVALID_VALUE):
    errors = jp.validate(spec, df)
    assert [(e.code, e.path) for e in errors] == [(code, path)], errors
    return errors[0]


def legend(fig):
    return [t.get_text() for leg in fig.legends for t in leg.get_texts()]


# 1 -- the briefing's worked example ----------------------------------------


def test_the_worked_example_does_what_its_sentence_says(df):
    assert briefing.EXAMPLE_REQUEST in jp.contract()
    pf = jp.build_frame(briefing.EXAMPLE, df)
    months = df["date"].dt.to_period("M").dt.to_timestamp()
    assert set(pf["color"]) == {"North", "South"}
    assert sorted(pf["x"].unique()) == sorted(months.unique())[-6:]
    wanted = df[df["region"].isin(["North", "South"]) & (months >= pf["x"].min())]
    assert pf["y"].sum() == pytest.approx(wanted["revenue"].sum())


# 2 -- scales ---------------------------------------------------------------


@pytest.mark.parametrize("values", [[-5.0, -1.0], [0.0, 3.0]])
def test_log_scale_needs_positive_drawn_values(values):
    df = pd.DataFrame({"k": ["a", "b"], "v": values})
    spec = {"viz_type": "bar", "encoding": {
        "x": "k", "y": {"field": "v", "aggregate": "sum", "scale": "log"}}}
    assert "symlog" in rejected(spec, df, "encoding.y.scale").hint
    spec["encoding"]["y"]["scale"] = "symlog"
    assert jp.validate(spec, df) == []


def test_log_scale_judges_the_aggregate_not_the_rows():
    df = pd.DataFrame({"k": ["a", "a"], "v": [-1.0, 5.0]})
    assert jp.validate({"viz_type": "bar", "encoding": {
        "x": "k", "y": {"field": "v", "aggregate": "sum", "scale": "log"}}}, df) == []


@pytest.mark.parametrize("viz,role,field,code", [
    ("line", "x", "date", Code.TYPE_MISMATCH),
    ("bar", "x", "units", Code.INVALID_VALUE),     # bars sit at positions
    ("line", "color", "region", Code.INVALID_VALUE),
])
def test_a_scale_with_nothing_to_scale_is_rejected(df, viz, role, field, code):
    encoding = {"x": {"field": "date"}, "y": {"field": "revenue", "aggregate": "sum"}}
    encoding[role] = {"field": field, "scale": "log"}
    rejected({"viz_type": viz, "encoding": encoding}, df,
             f"encoding.{role}.scale", code)


# 3, 4 -- stacking ----------------------------------------------------------


def test_seaborn_cannot_stack_and_says_so(df):
    spec = {**SERIES, "stacked": True, "backend": "seaborn"}
    assert "matplotlib" in rejected(spec, df, "style.stacked").hint
    assert [e.path for e in jp.validate(spec)] == ["style.stacked"]  # no data needed


@pytest.mark.parametrize("viz", ["line", "scatter", "box"])
def test_types_that_cannot_stack(df, viz):
    spec = {"viz_type": viz, "x_axis": "region", "y_axis": "revenue", "stacked": True}
    assert "style.stacked" in [e.path for e in jp.validate(spec, df)]


def test_stacked_with_one_series_is_a_harmless_no_op(df):
    assert jp.validate({**BAR, "stacked": True}, df) == []
    assert jp.validate({**BAR, "stacked": True, "backend": "seaborn"}, df) == []
    assert jp.validate({**BAR, "agg": "mean", "stacked": True}, df) == []


@pytest.mark.parametrize("agg", ["mean", "median", "min", "max", "std", "nunique"])
def test_only_additive_aggregates_stack(df, agg):
    rejected({**SERIES, "agg": agg, "stacked": True}, df, "style.stacked")


def test_negative_parts_stack_below_zero_instead_of_hiding_others():
    df = pd.DataFrame({"k": ["a", "a"], "s": ["p", "n"], "v": [5.0, -3.0]})
    ax = jp.plot({**BAR, "x_axis": "k", "y_axis": "v", "group_by": "s",
                  "stacked": True}, df).axes[0]
    spans = sorted(sorted([p.get_y(), p.get_y() + p.get_height()]) for p in ax.patches)
    assert spans == [[-3.0, 0.0], [0.0, 5.0]]


def test_a_stacked_area_runs_left_to_right_whatever_the_sort(df):
    ax = jp.plot({"viz_type": "area", "x_axis": "units", "y_axis": "revenue",
                  "agg": "sum", "group_by": "channel", "stacked": True,
                  "sort": "-y"}, df).axes[0]
    xs = ax.collections[0].get_paths()[0].vertices[:, 0]
    assert np.count_nonzero(np.diff(np.sign(np.diff(xs[xs.nonzero()])))) <= 4


# 5 -- grouped boxes --------------------------------------------------------


def test_box_draws_one_box_per_category_and_series(df):
    spec = {"viz_type": "box", "x_axis": "region", "y_axis": "price",
            "group_by": "channel"}
    fig = jp.plot(spec, df)
    assert len(fig.axes[0].patches) == 4 * 2
    assert set(legend(fig)) == {"Store", "Online"}


def test_box_colored_by_its_own_x_stays_centered(df):
    ax = jp.plot({"viz_type": "box", "x_axis": "region", "y_axis": "price",
                  "group_by": "region"}, df).axes[0]
    centers = [p.get_path().get_extents().x0 + p.get_path().get_extents().width / 2
               for p in ax.patches]
    assert sorted(centers) == pytest.approx([0, 1, 2, 3])


# 6 -- bin.step -------------------------------------------------------------


@pytest.mark.parametrize("backend", ["matplotlib", "seaborn"])
def test_bin_step_sets_the_histogram_bar_width(df, backend):
    ax = jp.plot({"viz_type": "hist", "backend": backend,
                  "encoding": {"x": {"field": "price", "bin": {"step": 25}}}},
                 df).axes[0]
    bars = [p for p in ax.patches if p.get_width()]
    assert [p.get_width() for p in bars] == pytest.approx([25] * len(bars))
    assert sum(p.get_height() for p in bars) == len(df)


@pytest.mark.parametrize("bin_", [{"step": 0.001}, {"step": 1, "maxbins": 10}])
def test_a_step_that_yields_too_many_bins(df, bin_):
    spec = {"viz_type": "hist", "encoding": {"x": {"field": "price", "bin": bin_}}}
    assert "at least" in rejected(spec, df, "encoding.x.bin.step").hint


def test_only_numbers_are_binned(df):
    rejected({"viz_type": "bar", "encoding": {
        "x": {"field": "region", "bin": True}, "y": {"aggregate": "count"}}},
        df, "encoding.x.bin", Code.TYPE_MISMATCH)


# 7 -- aggregates on charts that draw rows ----------------------------------


@pytest.mark.parametrize("viz", ["scatter", "box", "violin"])
def test_row_charts_do_not_aggregate(df, viz):
    spec = {"viz_type": viz, "backend": "seaborn", "x_axis": "price" if viz == "scatter"
            else "region", "y_axis": "revenue", "agg": "mean"}
    rejected(spec, df, "encoding.y.aggregate", Code.AGGREGATE_INVALID)


def test_a_flat_agg_on_a_histogram_says_what_is_wrong(df):
    spec = {"viz_type": "hist", "x_axis": "revenue", "agg": "sum"}
    err = rejected(spec, df, "encoding.y.aggregate", Code.AGGREGATE_INVALID)
    assert "needs 'field'" not in err.message and "agg" in err.hint


@pytest.mark.parametrize("spec", [
    {"viz_type": "hist", "x_axis": "price", "agg": "count"},
    {"mark": "bar", "encoding": {"x": {"field": "price", "bin": True},
                                 "y": {"aggregate": "count", "title": "Orders"}}},
    {"viz_type": "hist", "encoding": {"x": "price",
                                      "y": {"field": "price", "aggregate": "count"}}},
])
def test_a_histogram_may_spell_out_its_count(df, spec):
    if spec.get("mark"):
        spec = {**spec, "mark": "hist"}
    assert jp.validate(spec, df) == []
    assert list(jp.build_frame(spec, df).columns) == ["x"]
    assert sum(p.get_height() for p in jp.plot(spec, df).axes[0].patches) == len(df)


# 8 -- names ----------------------------------------------------------------


@pytest.mark.parametrize("patch,path,suggestion", [
    ({"theme": "drak"}, "style.theme", "dark"),
    ({"palette": "defalt"}, "style.palette", "default"),
    ({"sort": "revenu"}, "data.sort.by", "revenue"),
])
def test_unknown_names_are_rejected_with_a_suggestion(df, patch, path, suggestion):
    assert suggestion in rejected({**BAR, **patch}, df, path).did_you_mean


def test_sorting_by_column_or_label_is_honoured(df):
    by_y = jp.build_frame({**BAR, "sort": "-y"}, df)
    for by in ("-revenue", "-sum(revenue)"):
        assert jp.build_frame({**BAR, "sort": by}, df).equals(by_y)


def test_color_scheme_overrides_the_palette(df):
    spec = {**SERIES, "palette": "default",
            "encoding": {"color": {"field": "region", "scheme": "safe3"}}}
    del spec["group_by"]
    assert paths(spec, df) == [(Code.CARDINALITY_TOO_HIGH, "encoding.color.field")]
    spec["encoding"]["color"]["scheme"] = "safe4"
    assert (Code.INVALID_VALUE, "encoding.color.scheme") in paths(spec, df)


@pytest.mark.parametrize("backend", ["matplotlib", "seaborn"])
def test_color_scheme_names_the_continuous_ramp(df, backend):
    spec = {"viz_type": "scatter", "backend": backend, "x_axis": "price",
            "y_axis": "revenue",
            "encoding": {"color": {"field": "satisfaction", "scheme": "viridis"}}}
    fig = jp.plot(spec, df)
    assert fig.axes[0].collections[0].get_cmap().name == "viridis"
    spec["encoding"]["color"]["scheme"] = "Viridis"
    assert "viridis" in jp.validate(spec, df)[0].did_you_mean


# 9 -- annotate -------------------------------------------------------------


@pytest.mark.parametrize("spec,expected", [
    (BAR, 4),
    ({**BAR, "backend": "seaborn"}, 4),
    ({**SERIES, "stacked": True}, 8),
    ({**SERIES, "backend": "seaborn"}, 8),
    ({**BAR, "viz_type": "line"}, 4),
    ({**BAR, "viz_type": "line", "backend": "seaborn"}, 4),
    ({**SERIES, "viz_type": "area", "stacked": True}, 8),
])
def test_annotate_writes_every_value(df, spec, expected):
    ax = jp.plot({**spec, "annotate": True}, df).axes[0]
    assert len([t for t in ax.texts if t.get_text()]) == expected


@pytest.mark.parametrize("viz", ["scatter", "hist", "box"])
def test_annotate_is_rejected_where_it_means_nothing(df, viz):
    spec = {"viz_type": viz, "x_axis": "price", "annotate": True}
    assert "style.annotate" in [e.path for e in jp.validate(spec, df)]


# 10 -- the cardinality hint ------------------------------------------------


def test_the_cardinality_hint_does_not_suggest_limit_for_series():
    df = pd.DataFrame({"k": ["a"] * 30, "s": [f"s{i}" for i in range(30)], "v": 1.0})
    for role in ("color", "facet"):
        err = rejected({"viz_type": "bar", "encoding": {
            "x": "k", "y": {"field": "v", "aggregate": "sum"}, role: "s"}},
            df, f"encoding.{role}.field", Code.CARDINALITY_TOO_HIGH)
        assert "limit" not in err.hint


def test_a_top_n_lifts_the_x_ceiling_only_with_a_sort():
    df = pd.DataFrame({"k": [f"k{i}" for i in range(400)], "v": range(400)})
    spec = {"viz_type": "bar", "x_axis": "k", "y_axis": "v", "agg": "sum",
            "limit": 10}
    rejected(spec, df, "encoding.x.field", Code.CARDINALITY_TOO_HIGH)
    assert jp.validate({**spec, "sort": "-y"}, df) == []


def test_cardinality_counts_what_is_drawn_after_bucketing(df):
    spec = {"viz_type": "line", "x_axis": "date", "y_axis": "revenue", "agg": "sum",
            "time_unit": "month",
            "encoding": {"color": {"field": "date", "time_unit": "year"}}}
    assert legend(jp.plot(spec, df)) == ["2024", "2025"]


# 11 -- figures -------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["png", "svg", "base64"])
def test_serialized_output_leaves_no_figure_open(df, fmt):
    plt.close("all")
    jp.plot(BAR, df, output=fmt)
    jp.plot({**BAR, "output": {"format": fmt}}, df)
    assert plt.get_fignums() == []


def test_a_failed_render_leaves_no_figure_open(df, monkeypatch):
    from jsonplot.render.mpl.bar import BarRenderer

    def boom(*args):
        raise RuntimeError("renderer failed")

    monkeypatch.setattr(BarRenderer, "draw", boom)
    plt.close("all")
    with pytest.raises(RuntimeError):
        jp.plot(BAR, df)
    assert plt.get_fignums() == []


def test_the_output_argument_keeps_the_look_and_writes_no_file(df, tmp_path):
    path = tmp_path / "chart.png"
    data = jp.plot({**BAR, "output": {"path": str(path), "transparent": True}},
                   df, output="png")
    assert not path.exists()
    assert plt.imread(io.BytesIO(data))[0, 0, 3] == 0


def test_the_cli_renders_a_contract_that_asks_for_another_format(df, tmp_path):
    from jsonplot import cli

    data, spec, out = tmp_path / "d.csv", tmp_path / "s.json", tmp_path / "o.png"
    df.to_csv(data, index=False)
    spec.write_text('{"viz_type": "bar", "x_axis": "region", "y_axis": "revenue",'
                    ' "agg": "sum", "format": "png"}')
    assert cli.main(["render", str(spec), str(data), "-o", str(out)]) == 0
    assert out.read_bytes()[:4] == b"\x89PNG"


# 12 -- nothing to draw -----------------------------------------------------


@pytest.mark.parametrize("agg", ["sum", "mean", "max", "nunique", None])
def test_an_all_null_measure_is_an_empty_result(agg):
    df = pd.DataFrame({"k": ["a", "b"], "v": [np.nan, np.nan]})
    spec = {"viz_type": "bar", "x_axis": "k", "y_axis": "v"}
    if agg:
        spec["agg"] = agg
    rejected(spec, df, "encoding.y.field", Code.EMPTY_RESULT)


def test_std_of_single_rows_is_an_empty_result():
    df = pd.DataFrame({"k": ["a", "b"], "v": [1.0, 2.0]})
    rejected({"viz_type": "bar", "x_axis": "k", "y_axis": "v", "agg": "std"},
             df, "encoding.y", Code.EMPTY_RESULT)


# the rest of the audit ------------------------------------------------------


@pytest.mark.parametrize("viz", ["line", "area", "scatter", "hist"])
def test_only_some_types_turn_horizontal(df, viz):
    spec = {"viz_type": viz, "x_axis": "price", "orientation": "horizontal"}
    assert "style.orientation" in [e.path for e in jp.validate(spec, df)]


def test_horizontal_violin_without_x(df):
    ax = jp.plot({"viz_type": "violin", "backend": "seaborn", "y_axis": "price",
                  "orientation": "horizontal"}, df).axes[0]
    assert ax.get_xlabel() == "price"
    assert ax.get_xlim()[1] > 100


def test_time_unit_without_aggregate_sees_the_repeated_buckets():
    df = pd.DataFrame({"d": pd.date_range("2024-01-01", periods=40), "v": 1.0})
    rejected({"viz_type": "line", "x_axis": "d", "y_axis": "v", "time_unit": "month"},
             df, "encoding.y.aggregate", Code.AGGREGATE_REQUIRED)


def test_only_the_measure_aggregates(df):
    rejected({"viz_type": "bar", "encoding": {
        "x": {"field": "units", "aggregate": "sum"},
        "y": {"field": "revenue", "aggregate": "sum"}}},
        df, "encoding.x.aggregate", Code.AGGREGATE_INVALID)


def test_missing_series_are_drawn_and_named():
    df = pd.DataFrame({"k": ["a", "a"], "s": ["p", None], "v": [1.0, 2.0]})
    fig = jp.plot({"viz_type": "bar", "x_axis": "k", "y_axis": "v", "agg": "sum",
                   "group_by": "s"}, df)
    assert sorted(legend(fig)) == ["(missing)", "p"]
    assert len(fig.axes[0].patches) == 2


def test_too_many_line_styles(df):
    rejected({"viz_type": "line", "x_axis": "date", "y_axis": "revenue", "agg": "sum",
              "time_unit": "month",
              "encoding": {"style": {"field": "units", "type": "ordinal"}}}, df,
             "encoding.style.field", Code.CARDINALITY_TOO_HIGH)


def test_a_size_title_is_rejected(df):
    rejected({"viz_type": "scatter", "x_axis": "price", "y_axis": "revenue",
              "encoding": {"size": {"field": "units", "title": "Units"}}},
             df, "encoding.size.title")


def test_channel_titles_reach_the_legend_and_the_facets(df):
    fig = jp.plot({**BAR, "encoding": {
        "color": {"field": "channel", "title": "Sold through"},
        "facet": {"field": "channel", "title": "Via"}}}, df)
    assert fig.legends[0].get_title().get_text() == "Sold through"
    assert fig.axes[0].get_title(loc="left").startswith("Via: ")


def test_legend_none_hides_the_color_bar(df):
    fig = jp.plot({"viz_type": "scatter", "x_axis": "price", "y_axis": "revenue",
                   "legend": "none",
                   "encoding": {"color": {"field": "satisfaction"}}}, df)
    assert len(fig.axes) == 1


def test_seaborn_histogram_has_its_legend(df):
    fig = jp.plot({"viz_type": "hist", "backend": "seaborn", "x_axis": "price",
                   "group_by": "channel"}, df)
    assert set(legend(fig)) == {"Store", "Online"}


@pytest.mark.parametrize("viz", ["bar", "line", "box"])
def test_facets_sharing_x_agree_on_what_each_position_is(viz):
    df = pd.DataFrame({"f": ["one", "one", "two"], "k": ["a", "b", "b"],
                       "v": [1.0, 2.0, 3.0]})
    fig = jp.plot({"viz_type": viz, "x_axis": "k", "y_axis": "v", "facet_by": "f",
                   **({} if viz == "box" else {"agg": "sum"})}, df)
    first, second = fig.axes
    assert [t.get_text() for t in first.get_xticklabels()] == ["a", "b"]
    drawn = (second.lines[0].get_xdata() if viz == "line" else
             [p.get_path().get_extents().x0 + p.get_path().get_extents().width / 2
              if viz == "box" else p.get_x() + p.get_width() / 2
              for p in second.patches])
    assert list(drawn) == pytest.approx([1])
