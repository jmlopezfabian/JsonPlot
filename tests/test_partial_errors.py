"""A contract with a refused part still has the rest of it checked."""

import copy

import pytest
from gallery import CONTRACTS
from sample_data import sales

import jsonplot as jp
from jsonplot.spec.parse import canonical_dict, parse_spec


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
    for role in spec["encoding"]:
        for key, value in (("type", "weird"), ("aggregate", "total"), ("time_unit", "decade"),
                           ("bin", {"maxbins": 1}), ("scale", "cubic"), ("domain", [1]),
                           ("fild", "x"), ("title", 3)):
            yield ("encoding", role, key), value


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
    truth = [(path, value, set(found(_changed(base, path, value), df)))
             for path, value in _data_mistakes(base)]
    for bad_path, bad_value in _shape_mistakes(base):
        for path, value, wanted in truth:
            if path[:len(bad_path)] == bad_path or bad_path[:len(path)] == path:
                continue
            both = _changed(_changed(base, path, value), bad_path, bad_value)
            parsed, refused = parse_spec(both)
            assert parsed is None
            extra = set(found(both, df)) - {(e.code, e.path) for e in refused}
            assert extra <= wanted, (path, value, bad_path, bad_value)
            added += len(extra)
    assert added
