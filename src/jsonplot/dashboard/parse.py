"""Shape validation: a raw dashboard contract into a `Dashboard`.

Every control and every item is validated on its own, so one broken tile does
not hide the mistakes in the others: the whole list comes back at once.
Never raises on an invalid contract.
"""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from pydantic import BaseModel, ValidationError

from ..binding.errors import Code, SpecError, close_matches
from ..spec.models import Filter
from ..spec.parse import canonical_dict, salvage
from .models import ITEM_KINDS, MAX_COLUMNS, Control, Dashboard, Item, Kpi, Table


def parse_dashboard(raw: Any) -> tuple[Dashboard | None, list[SpecError]]:
    """Raw contract (dict, JSON string or `Dashboard`) -> `(Dashboard, [])`, or
    `(None, errors)`. Checks everything that can be checked without the data,
    the shape of the chart contracts included."""
    raw, errors = load(raw)
    if raw is None:
        return None, errors
    errors = shape_errors(raw) + [e for _, e in chart_errors(raw, None)]
    if errors:
        return None, errors
    return Dashboard.model_validate(raw), []


def load(raw: Any) -> tuple[dict | None, list[SpecError]]:
    """The contract as a plain dict."""
    if isinstance(raw, Dashboard):
        return raw.model_dump(exclude_unset=True), []
    if isinstance(raw, (str, bytes)):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as exc:
            return None, [SpecError(Code.INVALID_JSON, "$", f"malformed JSON: {exc.msg}",
                                    hint=f"line {exc.lineno}, column {exc.colno}")]
    if not isinstance(raw, dict):
        return None, [SpecError(Code.INVALID_JSON, "$",
                                f"the dashboard must be an object, not {type(raw).__name__}")]
    return raw, []


def shape_errors(raw: dict) -> list[SpecError]:
    """Everything wrong with the dashboard itself; chart contracts are
    reported by `chart_errors`."""
    errors: list[SpecError] = []
    version = raw.get("version")
    if version is not None and version != "1.0":
        return [SpecError(Code.UNSUPPORTED_VERSION, "version",
                          f"unsupported dashboard version: {version!r}",
                          hint="this build speaks version '1.0'")]

    # the top level, with the lists left for later
    top = {k: v for k, v in raw.items() if k not in ("controls", "items")}
    top["items"] = [{"text": ""}]
    errors += _check(Dashboard, top, "")

    columns = raw.get("columns", 1)
    if not (isinstance(columns, int) and 1 <= columns <= MAX_COLUMNS):
        columns = MAX_COLUMNS

    fields: list[str] = []
    controls = raw.get("controls", [])
    if not isinstance(controls, list):
        errors.append(SpecError(Code.INVALID_VALUE, "controls", "'controls' must be a list"))
        controls = []
    for i, control in enumerate(controls):
        errors += _check(Control, control, f"controls[{i}]")
        field = control.get("field") if isinstance(control, dict) else None
        if isinstance(field, str):
            if field in fields:
                errors.append(SpecError(
                    Code.INVALID_VALUE, f"controls[{i}].field",
                    f"there is already a control on '{field}'",
                    hint="one control per column"))
            fields.append(field)

    items = raw.get("items")
    if not isinstance(items, list) or not items:
        missing = "items" not in raw
        errors.append(SpecError(
            Code.MISSING_FIELD if missing else Code.INVALID_VALUE, "items",
            "required field is missing" if missing else "'items' must be a non-empty list"))
        return errors
    for i, item in enumerate(items):
        errors += _item_errors(item, f"items[{i}]", fields, columns)
    return errors


def _item_errors(item: Any, path: str, fields: list[str], columns: int) -> list[SpecError]:
    if not isinstance(item, dict):
        return [SpecError(Code.INVALID_VALUE, path, "an item must be an object")]
    errors = []
    kinds = [k for k in ITEM_KINDS if item.get(k) is not None]
    if len(kinds) != 1:
        unknown = [k for k in item if k not in Item.model_fields]
        errors.append(SpecError(
            Code.MISSING_FIELD if not kinds else Code.INVALID_VALUE, path,
            f"an item needs exactly one of {', '.join(ITEM_KINDS)}; this one has "
            f"{', '.join(kinds) or 'none'}",
            did_you_mean=[m for k in unknown for m in close_matches(k, ITEM_KINDS, 1)]))

    # nested blocks are validated on their own so their paths and hints are precise
    own = {k: v for k, v in item.items() if k not in ("kpi", "table", "chart")}
    errors += _check(Item, own, path)
    if "kpi" in item and item["kpi"] is not None:
        errors += _check(Kpi, item["kpi"], f"{path}.kpi")
    if "table" in item and item["table"] is not None:
        errors += _check(Table, item["table"], f"{path}.table")
    if item.get("chart") is not None and not isinstance(item["chart"], dict):
        errors.append(SpecError(Code.INVALID_VALUE, f"{path}.chart",
                                "'chart' must be a chart contract object"))

    width = item.get("width")
    if isinstance(width, int) and width > columns:
        errors.append(SpecError(
            Code.INVALID_VALUE, f"{path}.width",
            f"width {width} does not fit in a dashboard of {columns} column(s)",
            hint="raise 'columns' or lower 'width'"))

    ignores = item.get("ignores")
    if isinstance(ignores, list):
        if ignores and kinds == ["text"]:
            errors.append(SpecError(Code.INVALID_VALUE, f"{path}.ignores",
                                    "a text item uses no data, so there is nothing to ignore",
                                    hint="drop 'ignores'"))
        for j, name in enumerate(ignores):
            if isinstance(name, str) and name not in fields:
                errors.append(SpecError(
                    Code.INVALID_VALUE, f"{path}.ignores[{j}]",
                    f"there is no control on {name!r}",
                    hint="'ignores' lists the 'field' of controls to skip",
                    did_you_mean=close_matches(name, fields)))
    return errors


def chart_errors(raw: dict, df) -> list[tuple[int, SpecError]]:
    """The errors of every chart contract, as `(item index, error)`, with paths
    prefixed `items[i].chart`. With a `df` they are checked against the data."""
    from ..api import validate

    out: list[tuple[int, SpecError]] = []
    items = raw.get("items")
    for i, item in enumerate(items if isinstance(items, list) else []):
        chart = item.get("chart") if isinstance(item, dict) else None
        if not isinstance(chart, dict):
            continue
        prefix = f"items[{i}].chart"
        found = validate(chart, df)
        parsed = salvage(canonical_dict(chart))
        if parsed is not None:
            known = {e.path for e in found}
            found = found + [e for e in _refused_output(parsed) if e.path not in known]
        out += [(i, prefixed(e, prefix)) for e in found]
    return out


def _refused_output(spec) -> list[SpecError]:
    """Output options a dashboard cannot honour: it shows the chart, it never
    writes a file or hands back a string."""
    errors = []
    if spec.output.path is not None:
        errors.append(SpecError(Code.INVALID_VALUE, "output.path",
                                "a dashboard does not write files",
                                hint="drop 'path'"))
    if spec.output.format in ("svg", "base64"):
        errors.append(SpecError(Code.INVALID_VALUE, "output.format",
                                f"a dashboard cannot show {spec.output.format!r} output",
                                hint="drop 'format'"))
    return errors


def prefixed(error: SpecError, prefix: str) -> SpecError:
    path = prefix if error.path == "$" else f"{prefix}.{error.path}"
    return replace(error, path=path)


# --------------------------------------------------------------------------


def _check(model: type[BaseModel], value: Any, path: str) -> list[SpecError]:
    try:
        model.model_validate(value)
    except ValidationError as exc:
        return [_translate(model, err, path) for err in exc.errors()]
    return []


def _translate(model: type[BaseModel], err: dict, prefix: str) -> SpecError:
    loc, etype = tuple(err["loc"]), err["type"]
    path = prefix
    for part in loc:
        path += f"[{part}]" if isinstance(part, int) else (f".{part}" if path else str(part))
    path = path or "$"
    if etype == "extra_forbidden":
        owner = Filter if "filters" in loc else model
        names = list(owner.model_fields)
        return SpecError(Code.UNKNOWN_FIELD, path, f"unknown field: {str(loc[-1])!r}",
                         hint="fields accepted here: " + ", ".join(sorted(names)),
                         did_you_mean=close_matches(str(loc[-1]), names))
    if etype == "missing":
        return SpecError(Code.MISSING_FIELD, path, "required field is missing")
    if etype == "literal_error":
        expected = err.get("ctx", {}).get("expected", "")
        options = [t.strip().strip("'\"") for t in expected.replace(" or ", ", ").split(",")]
        return SpecError(Code.INVALID_VALUE, path, f"value not allowed: {err['input']!r}",
                         hint=f"valid values: {expected}",
                         did_you_mean=close_matches(str(err["input"]), options))
    return SpecError(Code.INVALID_VALUE, path, err["msg"].removeprefix("Value error, "))
