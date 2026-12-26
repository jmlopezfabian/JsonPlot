"""A contract with a refused part still has the rest of it checked."""

import copy

import pytest
from gallery import CONTRACTS
from sample_data import sales

import jsonplot as jp
from jsonplot.spec.parse import canonical_dict, parse_spec, salvage


@pytest.fixture(scope="module")
def df():
    return sales(400)


def found(spec, df=None):
    return [(e.code, e.path) for e in jp.validate(spec, df)]


def test_a_bad_value_does_not_hide_a_misspelled_column(df):
    errors = jp.validate({"viz_type": "bar", "x_axis": "regionn", "y_axis": "revenue",
                          "agg": "total"}, df)
    assert [(e.code, e.path) for e in errors] == [
        ("INVALID_VALUE", "encoding.y.aggregate"), ("COLUMN_NOT_FOUND", "encoding.x.field")]
    assert errors[1].did_you_mean == ["region"]


def test_plot_and_inspect_report_the_same_list(df):
    spec = {"viz_type": "bar", "x_axis": "regionn", "y_axis": "revenue", "agg": "total"}
    wanted = [e.to_dict() for e in jp.validate(spec, df)]
    assert jp.inspect(spec, df)["errors"] == wanted
    with pytest.raises(jp.SpecErrorGroup) as caught:
        jp.plot(spec, df)
    assert [e.to_dict() for e in caught.value.errors] == wanted


def test_what_follows_from_the_refused_part_is_not_reported(df):
    base = {"viz_type": "bar", "x_axis": "region"}
    # rows repeat only because the aggregate was refused
    assert found({**base, "y_axis": "revenue", "agg": "total"}, df) == [
        ("INVALID_VALUE", "encoding.y.aggregate")]
    # y is missing only because its name is misspelled
    assert found({**base, "y_axs": "revenue"}, df) == [("UNKNOWN_FIELD", "y_axs")]
    assert found({"viz_type": "bar", "encoding": {
        "x": {"field": "region"}, "yy": {"field": "revenue"}}}, df) == [
        ("UNKNOWN_FIELD", "encoding.yy")]


def test_columns_are_checked_whatever_was_refused(df):
    spec = {"viz_type": "barr",
            "encoding": {"x": "regionn", "y": {"column": "revenu", "aggregate": "sum"}},
            "data": {"filters": [{"field": "channel", "op": "is", "value": "Store"},
                                 {"field": "chanel", "op": "eq", "value": "Store"}]},
            "layers": [{"viz_type": "line", "y": {"field": "satisfacton"}}]}
    assert set(found(spec, df)) == {
        ("INVALID_VALUE", "viz_type"), ("INVALID_VALUE", "data.filters[0].op"),
        ("COLUMN_NOT_FOUND", "encoding.x.field"), ("COLUMN_NOT_FOUND", "encoding.y.field"),
        ("COLUMN_NOT_FOUND", "data.filters[1].field"),
        ("COLUMN_NOT_FOUND", "layers[0].y.field")}


def test_a_type_the_backend_lacks_does_not_hide_a_column(df):
    spec = {"viz_type": "violin", "backend": "matplotlib", "x_axis": "regionn",
            "y_axis": "satisfaction"}
    assert found(spec, df) == [("RENDERER_NOT_FOUND", "viz_type"),
                               ("COLUMN_NOT_FOUND", "encoding.x.field")]


def test_without_data_a_missing_channel_is_reported():
    assert found({"viz_type": "bar", "x_axis": "region"}) == [("MISSING_CHANNEL", "encoding.y")]
    assert found({"viz_type": "bar", "x_axis": "a", "y_axis": "b", "agg": "total",
                  "theme": "nope"}) == [("INVALID_VALUE", "encoding.y.aggregate"),
                                        ("INVALID_VALUE", "style.theme")]


def test_the_contract_is_left_as_it_was(df):
    spec = {"viz_type": "bar", "encoding": {"x": {"field": "regionn"},
                                            "y": {"field": "revenue", "aggregate": "total"}}}
    before = copy.deepcopy(spec)
    jp.validate(spec, df)
    assert spec == before


def _line(**more):
    return {"viz_type": "line", "encoding": {
        "x": {"field": "date", "time_unit": "month"},
        "y": {"field": "revenue", "aggregate": "sum"}}, **more}


#: A contract with one refused value, and the value that was meant. What the
#: refused one breaks elsewhere must not be blamed on the parts that are right.
MISLEADING = {
    "a filter that made the log scale possible": (
        {"viz_type": "scatter", "encoding": {"x": "units", "y": {"field": "net", "scale": "log"}},
         "data": {"filters": [{"field": "net", "op": "greater", "value": 0}]}},
        ("data", "filters", 0, "op"), "gt"),
    "a filter that left one colour to stack": (
        {"viz_type": "bar", "style": {"stacked": True}, "encoding": {
            "x": "region", "y": {"field": "revenue", "aggregate": "mean"}, "color": "channel"},
         "data": {"filters": [{"field": "channel", "op": "is", "value": "Store"}]}},
        ("data", "filters", 0, "op"), "eq"),
    "the axis of a layer": (
        {"viz_type": "line", "encoding": {
            "x": {"field": "date", "time_unit": "month"},
            "y": {"field": "satisfaction", "aggregate": "mean", "domain": [1, 5]}},
         "layers": [{"viz_type": "bar", "axis": "rigth",
                     "y": {"field": "revenue", "aggregate": "sum"}}]},
        ("layers", 0, "axis"), "right"),
    "the type that makes a bar horizontal": (
        {"mark": "bar", "encoding": {
            "x": {"field": "revenue", "aggregate": "sum", "type": "quantitative"},
            "y": {"field": "region", "type": "nominl"}}},
        ("encoding", "y", "type"), "nominal"),
    "the axis of a reference line": (
        _line(style={"reference_lines": [{"axis": "X", "value": "2024-06-01"}]}),
        ("style", "reference_lines", 0, "axis"), "x"),
}


@pytest.mark.parametrize("name", MISLEADING)
def test_the_right_parts_are_not_blamed(name, df):
    df = df.assign(net=df["revenue"] - df["revenue"].median())
    spec, path, meant = MISLEADING[name]
    fixed = copy.deepcopy(spec)
    at = fixed
    for key in path[:-1]:
        at = at[key]
    at[path[-1]] = meant
    assert found(fixed, df) == []
    assert len(found(spec, df)) == 1


@pytest.mark.parametrize("spec, refused", [
    ({"mark": "bar", "encoding": {"x": {"field": "revenue", "aggregate": "sum"},
                                  "Y": {"field": "region", "type": "nominal"}}}, "encoding.Y"),
    ({"viz_type": "bar", "x_axis": "region", "y_axis": "revenue",
      "style": {"agg": "sum"}}, "style.agg"),
    ({"viz_type": "bar", "encoding": {"x": "region"},
      "style": {"y": {"field": "revenue"}}}, "style.y"),
    ({"viz_type": "line", "encoding": {"x": "date", "y": {"field": "revenue",
                                                          "aggregate": "sum"}},
      "data": {"limit": 5}, "output": {"sort": "-x"}}, "output.sort"),
    ({"viz_type": "hist", "x_axis": "revenue", "y_axis": "revenue", "aggr": "count"}, "aggr"),
])
def test_what_a_misplaced_key_leaves_missing_is_not_reported(spec, refused, df):
    assert found(spec, df) == [("UNKNOWN_FIELD", refused)]


def test_an_unknown_version_is_all_that_is_said(df):
    chart = {"viz_type": "bar", "x_axis": "nope", "y_axis": "revenue", "version": "2.0",
             "output": {"path": "x.png"}}
    assert found(chart, df) == [("UNSUPPORTED_VERSION", "version")]
    errors = jp.validate_dashboard({"items": [{"chart": chart}]}, df)
    assert [e.code for e in errors] == ["UNSUPPORTED_VERSION"]


def test_salvage_removes_every_refused_part_and_nothing_else():
    good = {"field": "a", "op": "eq", "value": 1}
    spec = salvage({"viz_type": "bar", "encoding": {"x": {"field": "a", "bin": {"maxbins": 1}},
                                                    "y": {"field": "b", "aggregate": "total"}},
                    "data": {"filters": [{"value": 1, "foo": 2}, good,
                                         {"field": 3, "op": "is"}, {**good, "field": "c"}]},
                    "style": {"figsize": [1, "x"], "theme": "dark"}})
    assert [f.field for f in spec.data.filters] == ["a", "c"]
    assert (spec.encoding.x.field, spec.encoding.y.field) == ("a", "b") or spec.encoding.y is None
    assert spec.style.theme == "dark"
    assert salvage({"encoding": {}}) is None


def test_an_unrelated_refusal_hides_neither_a_column_nor_the_colours(df):
    spec = {"viz_type": "hist", "dpi": "x", "encoding": {
        "x": "revenue", "y": {"field": "nope", "aggregate": "count"}}}
    assert found(spec, df) == [("INVALID_VALUE", "output.dpi"),
                               ("COLUMN_NOT_FOUND", "encoding.y.field")]
    spec = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum",
            "color_by": "date", "dpi": "x"}
    assert ("CARDINALITY_TOO_HIGH", "encoding.color.field") in found(spec, df)


def test_one_object_used_twice_is_two_mistakes(df):
    bad = {"field": "units", "op": "over", "value": 1}
    spec = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum",
            "data": {"filters": [bad, bad]}}
    assert found(spec, df) == [("INVALID_VALUE", f"data.filters[{i}].op") for i in (0, 1)]


def test_a_style_that_is_not_an_object_is_an_error(df):
    assert found({"viz_type": "barh", "x_axis": "region", "y_axis": "revenue", "agg": "sum",
                  "style": "dark"}, df)[0] == ("INVALID_VALUE", "style")


def test_an_item_of_a_list_is_not_reported_under_another_number(df):
    spec = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum",
            "style": {"reference_lines": [{"axis": "y"}, {"axis": "x", "value": 3}]}}
    assert found(spec, df) == [("MISSING_FIELD", "style.reference_lines[0].value")]


def test_a_repeated_column_name_is_an_error_not_a_crash(df):
    twice = df.rename(columns={"channel": "region"})
    spec = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum"}
    assert found(spec, twice) == [("INVALID_VALUE", "encoding.x.field")]
    assert found({**spec, "foo": 1}, twice) == [("UNKNOWN_FIELD", "foo")]
    assert found({**spec, "data": {"filters": [{"field": "region", "op": "eq", "value": 1}]}},
                 twice)[0] == ("INVALID_VALUE", "data.filters[0].field")


def test_a_dashboard_reports_the_output_it_cannot_honour_too(df):
    chart = {"viz_type": "bar", "x_axis": "regionn", "y_axis": "revenue", "agg": "total",
             "output": {"path": "x.png"}}
    errors = jp.validate_dashboard({"items": [{"chart": chart}]}, df)
    assert [e.path for e in errors] == [f"items[0].chart.{p}" for p in (
        "encoding.y.aggregate", "encoding.x.field", "output.path")]


# --------------------------------------------------------------------------
# Every error added is still there once the refused part is right
# --------------------------------------------------------------------------


def _changed(spec, path, value):
    """`spec` with `value` at `path`, or None if there is nowhere to put it."""
    out = copy.deepcopy(spec)
    at = out
    for key in path[:-1]:
        at = at.setdefault(key, {}) if isinstance(at, dict) else at[key]
        if not isinstance(at, (dict, list)):
            return None
    at[path[-1]] = value
    return out


def _shape_mistakes(spec):
    yield ("viz_type",), "barr"
    yield ("backend",), "plotly"
    yield ("y_axs",), "revenue"
    yield ("aggr",), "sum"
    yield ("style", "stacked"), "maybe"
    yield ("style", "palete"), "x"
    yield ("output", "dpi"), "high"
    yield ("data", "limit"), -1
    yield ("data", "filters"), [{"field": "region", "op": "is", "value": 1}]
    yield ("encoding", "colour"), "region"
    yield ("style", "reference_lines"), [{"axis": "X", "value": 3}]
    for role in spec["encoding"]:
        for key, value in (("type", "weird"), ("aggregate", "total"), ("time_unit", "decade"),
                           ("bin", {"maxbins": 1}), ("scale", "cubic"), ("domain", [1]),
                           ("fild", "x"), ("title", 3)):
            yield ("encoding", role, key), value


#: Mistakes inside something the base contract lacks, with what was meant: the
#: correction is to write it well, not to take it away.
_REPLACED = [
    (("layers",), [{"viz_type": "bar", "axis": "rigth", "y": {"field": "units"}}],
     [{"viz_type": "bar", "axis": "right", "y": {"field": "units"}}]),
    (("data", "filters"), [{"field": "units", "op": "over", "value": 5}],
     [{"field": "units", "op": "gt", "value": 5}]),
]


def _data_mistakes(spec):
    yield ("style", "theme"), "nope"
    yield ("style", "palette"), "nope"
    yield ("style", "stacked"), True
    yield ("style", "annotate"), True
    yield ("style", "orientation"), "horizontal"
    yield ("style", "reference_lines"), [{"axis": "x", "value": "text"}]
    yield ("data", "sort"), {"by": "zzz"}
    yield ("data", "limit"), 2
    yield ("data", "filters"), [{"field": "region", "op": "eq", "value": "nowhere"}]
    yield ("encoding", "size"), {"field": "units"}
    yield ("encoding", "color"), {"field": "revenue", "type": "nominal"}
    yield ("layers",), [{"viz_type": "line", "y": {"field": "channel", "aggregate": "mean"}}]
    for role in spec["encoding"]:
        for key, value in (("field", "nope"), ("field", "channel"), ("type", "temporal"),
                           ("aggregate", "mean"), ("time_unit", "month"), ("scale", "log"),
                           ("domain", [-5, -1]), ("bin", True)):
            yield ("encoding", role, key), value


@pytest.mark.parametrize("name", CONTRACTS)
def test_every_error_added_outlives_the_refused_part(name, df):
    base = canonical_dict(CONTRACTS[name])
    base["encoding"] = {role: ch if isinstance(ch, dict) else {"field": ch}
                        for role, ch in base["encoding"].items()}
    added = 0
    plain = [(path, value, None) for path, value in _shape_mistakes(base)]
    truths = {}
    for bad_path, bad_value, meant in plain + _REPLACED:
        corrected = base if meant is None else _changed(base, bad_path, meant)
        for n, (path, value) in enumerate(_data_mistakes(base)):
            if path[:len(bad_path)] == bad_path or bad_path[:len(path)] == path:
                continue
            key = (n, None if meant is None else bad_path)
            if key not in truths:
                truths[key] = set(found(_changed(corrected, path, value), df))
            both = _changed(_changed(base, path, value), bad_path, bad_value)
            parsed, refused = parse_spec(both)
            assert parsed is None
            extra = set(found(both, df)) - {(e.code, e.path) for e in refused}
            assert extra <= truths[key], (path, value, bad_path, bad_value)
            added += len(extra)
    assert added
