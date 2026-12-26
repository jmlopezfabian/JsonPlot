"""Registered chart types, heatmaps, axis domains, reference lines and layers."""

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import pytest

import jsonplot as jp
from jsonplot import cli
from jsonplot.binding.errors import Code
from jsonplot.spec.capabilities import CAPABILITIES


def rejected(spec, df, path, code=Code.INVALID_VALUE):
    errors = jp.validate(spec, df)
    assert [(e.code, e.path) for e in errors] == [(code, path)], errors
    assert errors[0].hint
    return errors[0]


def drawn(spec, df):
    assert jp.validate(spec, df) == []
    return jp.plot(spec, df)


def legend(fig):
    return [t.get_text() for leg in fig.legends for t in leg.get_texts()]


# -- a type registered from outside ----------------------------------------


class Waterfall(jp.Renderer):
    def draw(self, ax, ctx):
        steps = ctx.pf["y"].to_numpy(float)
        ax.bar(np.arange(len(steps)), steps, bottom=np.cumsum(steps) - steps)


WATERFALL = jp.Capability(
    required=("x", "y"), accepts={"x": ("nominal", "ordinal"), "y": ("quantitative",)},
    aggregates=True, measure="y", positional_x=True, from_zero=True,
    description="Running total, one step per category.",
)
STEPS = {"viz_type": "waterfall", "x_axis": "region", "y_axis": "revenue", "agg": "sum"}


@pytest.fixture
def waterfall():
    jp.register("waterfall", "matplotlib", capability=WATERFALL)(Waterfall)
    yield
    jp.unregister("waterfall")


def test_a_registered_type_validates_draws_and_is_advertised(df, waterfall, capsys):
    fig = drawn(STEPS, df)
    heights = [p.get_height() for p in fig.axes[0].patches]
    assert sum(heights) == pytest.approx(df["revenue"].sum())
    assert "waterfall" in jp.json_schema()["properties"]["viz_type"]["enum"]
    assert jp.tool_definition()["input_schema"] == jp.json_schema()
    assert "| `waterfall` |" in jp.contract()
    assert "waterfall" in jp.capability_summary()
    assert jp.supported()["waterfall"] == ["matplotlib"]
    assert cli.main(["types"]) == 0
    assert "waterfall" in capsys.readouterr().out


def test_its_options_are_held_to_its_capability(df, waterfall):
    rejected({**STEPS, "stacked": True}, df, "style.stacked")
    rejected({**STEPS, "backend": "seaborn"}, df, "viz_type", Code.RENDERER_NOT_FOUND)
    rejected({**STEPS, "group_by": "channel"}, df, "encoding.color",
             Code.CHANNEL_NOT_SUPPORTED)


def test_unregistering_takes_the_type_away_again(df):
    before = jp.json_schema()
    jp.register("waterfall", "matplotlib", capability=WATERFALL)(Waterfall)
    jp.unregister("waterfall")
    assert jp.json_schema() == before and "waterfall" not in CAPABILITIES
    error = jp.validate(STEPS, df)[0]
    assert (error.code, error.path) == (Code.INVALID_VALUE, "viz_type")


def test_an_unknown_type_suggests_a_close_one(df):
    assert "heatmap" in rejected({**STEPS, "viz_type": "heatmp"}, df,
                                 "viz_type").did_you_mean


def test_a_new_type_without_a_capability_fails_at_registration():
    with pytest.raises(ValueError, match="capability"):
        jp.register("waterfall", "matplotlib")
    with pytest.raises(ValueError, match="synonym"):
        jp.register("column", "matplotlib", capability=WATERFALL)
    with pytest.raises(ValueError, match="different capability"):
        jp.register("bar", "matplotlib", capability=WATERFALL)


def test_an_overridden_builtin_comes_back(df):
    jp.register("bar", "matplotlib")(Waterfall)
    jp.unregister("bar")
    from jsonplot.render.registry import get_renderer

    assert type(get_renderer("bar", "matplotlib")[0]).__name__ == "BarRenderer"


# -- heatmap ----------------------------------------------------------------

HEAT = {"viz_type": "heatmap", "encoding": {
    "x": "region", "y": "channel",
    "color": {"field": "revenue", "aggregate": "sum"}}}


def heat(**changes):
    return {**HEAT, "encoding": {**HEAT["encoding"], **changes}}


def test_heatmap_cells_are_the_aggregates(df):
    fig = drawn({**HEAT, "annotate": True}, df)
    ax = fig.axes[0]
    cells = ax.images[0].get_array()
    wanted = df.pivot_table("revenue", "channel", "region", "sum")
    assert [t.get_text() for t in ax.get_xticklabels()] == list(wanted.columns)
    assert [t.get_text() for t in ax.get_yticklabels()] == list(wanted.index)
    assert np.allclose(cells, wanted.to_numpy())
    assert len(ax.texts) == wanted.size
    assert fig.axes[-1].get_ylabel() == "sum(revenue)"  # the color bar


@pytest.mark.parametrize("spec", [
    {"viz_type": "heatmap", "x_axis": "region", "y_axis": "channel",
     "color_by": "revenue", "agg": "sum"},
    {"mark": "rect", "encoding": {
        "x": {"field": "region", "type": "N"}, "y": {"field": "channel", "type": "N"},
        "color": {"field": "revenue", "type": "Q", "aggregate": "sum"}}},
])
def test_heatmap_spellings(df, spec):
    pd.testing.assert_frame_equal(jp.build_frame(spec, df), jp.build_frame(HEAT, df))


def test_heatmap_over_time_bins_and_counts(df):
    spec = {"viz_type": "heatmap", "encoding": {
        "x": {"field": "date", "time_unit": "month"},
        "y": {"field": "price", "bin": {"maxbins": 4}},
        "color": {"aggregate": "count"}}}
    fig = drawn(spec, df)
    assert np.nansum(fig.axes[0].images[0].get_array().filled(np.nan)) == len(df)


def test_heatmap_facets_share_one_color_scale(df):
    fig = drawn(heat(x={"field": "date", "time_unit": "quarter"}, y="channel",
                     facet="region"), df)
    images = [ax.images[0] for ax in fig.axes if ax.images]
    assert len(images) == df["region"].nunique()
    assert len({im.get_clim() for im in images}) == 1
    assert len(fig.axes) == len([a for a in fig.axes if not a.images]) + len(images)


def test_heatmap_sort_and_limit_keep_the_top(df):
    spec = {**HEAT, "sort": "-color", "limit": 2}
    pf = jp.build_frame(spec, df)
    best = pf.loc[pf["color"].idxmax(), "x"]
    ax = drawn(spec, df).axes[0]
    assert ax.get_xticklabels()[0].get_text() == best
    assert len(ax.get_xticklabels()) == 2


def test_heatmap_seaborn(df):
    assert drawn({**HEAT, "backend": "seaborn"}, df).axes[0].images


@pytest.mark.parametrize("spec, path, code", [
    (heat(x="price"), "encoding.x", Code.TYPE_MISMATCH),
    (heat(color="revenue"), "encoding.color.aggregate", Code.AGGREGATE_REQUIRED),
    (heat(color="channel"), "encoding.color", Code.TYPE_MISMATCH),
    (heat(y={"field": "channel", "scale": "log"}), "encoding.y.scale",
     Code.INVALID_VALUE),
    ({**HEAT, "stacked": True}, "style.stacked", Code.INVALID_VALUE),
    ({**HEAT, "orientation": "horizontal"}, "style.orientation", Code.INVALID_VALUE),
])
def test_heatmap_refusals(df, spec, path, code):
    rejected(spec, df, path, code)


def test_heatmap_without_a_measure(df):
    spec = {"viz_type": "heatmap", "x_axis": "region", "y_axis": "channel"}
    rejected(spec, df, "encoding.color", Code.MISSING_CHANNEL)


# -- domain -----------------------------------------------------------------


def line(domain=None, x_domain=None, **extra):
    enc = {"x": {"field": "date", "time_unit": "month"},
           "y": {"field": "revenue", "aggregate": "sum"}}
    if domain:
        enc["y"]["domain"] = domain
    if x_domain:
        enc["x"]["domain"] = x_domain
    return {"viz_type": "line", "encoding": enc, **extra}


def bar(domain, **extra):
    return {"viz_type": "bar", "encoding": {
        "x": "region", "y": {"field": "revenue", "aggregate": "sum",
                             "domain": domain}}, **extra}


def test_domain_sets_the_limits(df):
    ax = drawn(line([1000, 9e6], ["2024-03-01", "2024-09-01"]), df).axes[0]
    assert ax.get_ylim() == (1000, 9e6)
    assert [mdates.num2date(v).month for v in ax.get_xlim()] == [3, 9]


def test_one_bound_may_be_open(df):
    ax = drawn(line([0, None]), df).axes[0]
    assert ax.get_ylim()[0] == 0 < ax.get_ylim()[1]


def test_domain_follows_a_horizontal_chart(df):
    ax = drawn(bar([0, 1e7], orientation="horizontal"), df).axes[0]
    assert ax.get_xlim() == (0, 1e7)


def test_vega_lite_scale_domain_and_zero(df):
    spec = {"mark": "line", "encoding": {
        "x": {"field": "date", "timeUnit": "yearmonth"},
        "y": {"field": "revenue", "aggregate": "sum",
              "scale": {"type": "log", "domain": [100, 1e6], "zero": False}}}}
    ax = drawn(spec, df).axes[0]
    assert ax.get_yscale() == "log" and ax.get_ylim() == (100, 1e6)
    for mark, zero in (("bar", True), ("line", False)):
        drawn({"mark": mark, "x_axis": "region", "encoding": {
            "x": "region", "y": {"field": "revenue", "aggregate": "sum",
                                 "scale": {"zero": zero}}}}, df)


@pytest.mark.parametrize("mark, zero", [("bar", False), ("area", False), ("line", True)])
def test_a_zero_that_cannot_be_honoured(df, mark, zero):
    spec = {"mark": mark, "encoding": {
        "x": "region", "y": {"field": "revenue", "aggregate": "sum",
                             "scale": {"zero": zero}}}}
    assert "domain" in rejected(spec, df, "encoding.y.scale").hint


@pytest.mark.parametrize("spec, path, code", [
    (line([10, 5]), "encoding.y.domain", Code.INVALID_VALUE),
    (line(["2024-01-01", 5]), "encoding.y.domain", Code.INVALID_VALUE),
    (line(["a", "b"]), "encoding.y.domain", Code.INVALID_VALUE),
    (line(["2024-01-01", None]), "encoding.y.domain", Code.TYPE_MISMATCH),
    (line(x_domain=[1, 2]), "encoding.x.domain", Code.TYPE_MISMATCH),
    (line([1e12, None]), "encoding.y.domain", Code.EMPTY_RESULT),
    (bar([100, None]), "encoding.y.domain", Code.INVALID_VALUE),
    (bar([None, -1]), "encoding.y.domain", Code.INVALID_VALUE),
    ({"viz_type": "bar", "encoding": {
        "x": {"field": "region", "domain": [0, 1]},
        "y": {"field": "revenue", "aggregate": "sum"}}},
     "encoding.x.domain", Code.INVALID_VALUE),
    ({"viz_type": "line", "encoding": {
        "x": {"field": "region", "domain": [0, 1]},
        "y": {"field": "revenue", "aggregate": "sum"}}},
     "encoding.x.domain", Code.INVALID_VALUE),
    ({"viz_type": "scatter", "encoding": {
        "x": "price", "y": {"field": "revenue", "scale": "log", "domain": [0, 10]}}},
     "encoding.y.domain", Code.INVALID_VALUE),
    ({"viz_type": "scatter", "encoding": {
        "x": "price", "y": "revenue", "color": {"field": "units", "domain": [0, 1]}}},
     "encoding.color.domain", Code.INVALID_VALUE),
])
def test_domain_refusals(df, spec, path, code):
    rejected(spec, df, path, code)


def test_a_domain_of_the_wrong_length(df):
    assert jp.validate(line([1, 2, 3]), df)[0].path == "encoding.y.domain"


# -- reference lines ----------------------------------------------------------


def with_lines(base, *lines):
    return {**base, "style": {"reference_lines": list(lines)}}


def dashed(ax):
    return [ln for ln in ax.lines if ln.get_linestyle() == "--"]


def test_reference_lines_widen_the_axis_and_carry_labels(df):
    spec = with_lines(bar(None), {"value": 2_000_000, "label": "target"})
    ax = drawn(spec, df).axes[0]
    assert dashed(ax)[0].get_ydata()[0] == 2_000_000 < ax.get_ylim()[1]
    assert "target" in [t.get_text() for t in ax.texts]


def test_reference_lines_follow_orientation_and_reach_every_facet(df):
    spec = with_lines({**bar(None), "orientation": "horizontal"}, {"value": 1e6})
    ax = drawn(spec, df).axes[0]
    assert dashed(ax)[0].get_xdata()[0] == 1e6 < ax.get_xlim()[1]

    faceted = line()
    faceted["encoding"]["facet"] = "region"
    fig = drawn(with_lines(faceted, {"axis": "x", "value": "2024-06-01"}), df)
    assert [len(dashed(ax)) for ax in fig.axes if ax.get_visible()] == [1] * df["region"].nunique()


def test_reference_line_in_the_flat_dialect_below_the_data(df):
    spec = {"viz_type": "scatter", "x_axis": "price", "y_axis": "revenue",
            "reference_lines": [{"value": -500}]}
    assert drawn(spec, df).axes[0].get_ylim()[0] < -500


@pytest.mark.parametrize("spec, path, code", [
    (with_lines(bar(None), {"axis": "x", "value": 1}),
     "style.reference_lines[0].axis", Code.INVALID_VALUE),
    (with_lines(line(), {"value": "2024-01-01"}),
     "style.reference_lines[0].value", Code.TYPE_MISMATCH),
    (with_lines(line(), {"axis": "x", "value": 3}),
     "style.reference_lines[0].value", Code.TYPE_MISMATCH),
    (with_lines(line([0, 10]), {"value": 20}),
     "style.reference_lines[0].value", Code.INVALID_VALUE),
    (with_lines({"viz_type": "line", "x_axis": "region", "y_axis": "revenue",
                 "agg": "sum"}, {"axis": "x", "value": 1}),
     "style.reference_lines[0].value", Code.INVALID_VALUE),
    (with_lines({"viz_type": "box", "encoding": {"y": "revenue"}},
                {"axis": "x", "value": 1}),
     "style.reference_lines[0].axis", Code.INVALID_VALUE),
    (with_lines(HEAT, {"value": 1}),
     "style.reference_lines[0].axis", Code.INVALID_VALUE),
])
def test_reference_line_refusals(df, spec, path, code):
    rejected(spec, df, path, code)


def test_a_histogram_takes_a_line_on_its_counts(df):
    spec = with_lines({"viz_type": "hist", "x_axis": "price"}, {"value": 10})
    assert dashed(drawn(spec, df).axes[0])


# -- layers -------------------------------------------------------------------

RIGHT = {"viz_type": "line", "axis": "right",
         "y": {"field": "satisfaction", "aggregate": "mean"}}


def layered(*layers, base="bar", **extra):
    return {"viz_type": base, "encoding": {
        "x": "region", "y": {"field": "revenue", "aggregate": "sum"}},
        "layers": list(layers or (RIGHT,)), **extra}


def test_layer_data_and_drawing(df):
    spec = layered(sort="-y")
    pf = jp.build_frame(spec, df)
    base, over = pf[pf["layer"] == 0], pf[pf["layer"] == 1]
    wanted = df.groupby("region")["satisfaction"].mean()
    assert list(over["x"]) == list(base["x"])
    assert np.allclose(over["y"], wanted[list(over["x"])])

    fig = drawn(spec, df)
    left, right = fig.axes
    assert np.allclose(right.lines[0].get_ydata(), over["y"])
    assert right.get_ylabel() == "mean(satisfaction)"
    assert legend(fig) == ["sum(revenue) (left)", "mean(satisfaction) (right)"]
    assert right.lines[0].get_color() != left.patches[0].get_facecolor()


def test_layers_follow_the_base_categories_after_limit(df):
    pf = jp.build_frame(layered(sort="-y", limit=2), df)
    assert len(pf) == 4 and pf["x"].nunique() == 2


def test_bar_layers_sit_beside_the_base_bars(df):
    spec = layered({"viz_type": "bar", "y": {"field": "units", "aggregate": "sum"},
                    "axis": "right"})
    left, right = drawn(spec, df).axes
    assert left.patches[0].get_x() + left.patches[0].get_width() <= \
        right.patches[0].get_x() + 1e-9


def test_layers_over_a_time_series_share_time_unit_and_filters(df):
    spec = {"viz_type": "area", "encoding": {
        "x": {"field": "date", "time_unit": "month"},
        "y": {"field": "revenue", "aggregate": "sum"}},
        "data": {"filters": [{"field": "region", "op": "eq", "value": "North"}]},
        "layers": [{"viz_type": "bar", "y": {"field": "units", "aggregate": "sum"},
                    "axis": "right"},
                   {"viz_type": "scatter", "y": {"aggregate": "count"}}],
        "annotate": True}
    pf = jp.build_frame(spec, df)
    north = df[df["region"] == "North"]
    assert pf[pf["layer"] == 1]["y"].sum() == north["units"].sum()
    assert pf[pf["layer"] == 2]["y"].sum() == len(north)
    assert len(drawn(spec, df).axes) == 2


def test_right_axis_takes_its_own_scale_and_domain(df):
    spec = layered({**RIGHT, "y": {**RIGHT["y"], "domain": [1, 5]}})
    assert drawn(spec, df).axes[1].get_ylim() == (1, 5)


def test_flat_spelling_inside_a_layer(df):
    flat = layered({"mark": "line", "y_axis": "satisfaction", "agg": "average",
                    "axis": "right"})
    pd.testing.assert_frame_equal(jp.build_frame(flat, df),
                                  jp.build_frame(layered(), df))


@pytest.mark.parametrize("spec, path, code", [
    (layered(backend="seaborn"), "layers", Code.INVALID_VALUE),
    (layered(orientation="horizontal"), "style.orientation", Code.INVALID_VALUE),
    (layered(palette="safe3", **{}) | {"layers": [RIGHT] * 3}, "layers",
     Code.INVALID_VALUE),
    (layered({**RIGHT, "y": "satisfaction"}), "layers[0].y.aggregate",
     Code.AGGREGATE_REQUIRED),
    (layered({**RIGHT, "y": {"field": "nope", "aggregate": "mean"}}),
     "layers[0].y.field", Code.COLUMN_NOT_FOUND),
    (layered({**RIGHT, "y": {"field": "channel", "aggregate": "mean"}}),
     "layers[0].y", Code.TYPE_MISMATCH),
    (layered({**RIGHT, "axis": "left", "y": {**RIGHT["y"], "domain": [0, 5]}}),
     "layers[0].y.domain", Code.INVALID_VALUE),
    (layered({**RIGHT, "viz_type": "bar", "y": {**RIGHT["y"], "domain": [3, 5]}}),
     "layers[0].y.domain", Code.INVALID_VALUE),
    (layered({**RIGHT, "y": {**RIGHT["y"], "time_unit": "month"}}),
     "layers[0].y.time_unit", Code.INVALID_VALUE),
])
def test_layer_refusals(df, spec, path, code):
    rejected(spec, df, path, code)


def test_only_bars_lines_and_areas_take_layers(df):
    spec = {"viz_type": "scatter", "x_axis": "price", "y_axis": "revenue",
            "layers": [RIGHT]}
    assert "layers" in [e.path for e in jp.validate(spec, df)]


@pytest.mark.parametrize("role", ["color", "facet"])
def test_layers_do_not_mix_with_color_or_facet(df, role):
    spec = layered()
    spec["encoding"][role] = "channel"
    rejected(spec, df, f"encoding.{role}", Code.CHANNEL_NOT_SUPPORTED)


def test_more_than_three_layers(df):
    assert jp.validate(layered(*[RIGHT] * 4), df)[0].path == "layers"


def test_vega_lite_layer_points_at_layers(df):
    error = jp.validate({"layer": [], "x_axis": "region", "y_axis": "revenue",
                         "viz_type": "bar", "agg": "sum"}, df)[0]
    assert error.path == "layer" and "'layers'" in error.hint
