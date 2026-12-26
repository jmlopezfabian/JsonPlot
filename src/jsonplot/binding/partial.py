"""What else is wrong with a contract whose shape was refused.

An agent that is told about a bad `agg` and, a round later, about the column it
misspelled in the same contract has spent two rounds on one. So the parts that
did parse are still compared with the data.

Only what stays true once the refused parts are fixed is reported. A refused
`agg` leaves rows that repeat, a misspelled `y_axs` leaves a missing `y`: those
are consequences, and telling an agent to fix them sends it the wrong way.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..spec.capabilities import CAPABILITIES
from ..spec.models import Spec
from ..spec.parse import canonical_dict, salvage
from .binder import bind, check_without_data, column_error
from .errors import Code, SpecError

#: Refusals after which there is nothing left to read.
_FATAL = frozenset({Code.INVALID_JSON, Code.UNSUPPORTED_VERSION})
#: Judged by the chart type alone, or by nothing but their own value.
_NAMES = frozenset({"style.theme", "style.palette"})
_FLAGS = _NAMES | {"style.stacked", "style.orientation", "style.annotate", "style.figsize"}
#: About one channel and its column, whatever the rest of the contract says.
_OF_A_CHANNEL = frozenset({Code.TYPE_MISMATCH, Code.AGGREGATE_INVALID, Code.INVALID_VALUE})


def further_errors(raw: Any, refused: list[SpecError],
                   df: pd.DataFrame | None) -> list[SpecError]:
    """The errors `refused` was hiding, without those it may have caused."""
    if any(e.code in _FATAL for e in refused):
        return []
    canonical = canonical_dict(raw)
    if canonical is None:
        return []
    out = [] if df is None else _missing_columns(canonical, list(df.columns))
    spec = raw if isinstance(raw, Spec) else salvage(canonical)
    if spec is not None:
        found = check_without_data(spec) if df is None else bind(spec, df)[1]
        paths = [e.path for e in refused]
        out += [e for e in found
                if e.code != Code.COLUMN_NOT_FOUND and _stands(e, refused, paths)]
    known = {(e.code, e.path) for e in refused}
    return [e for e in out if (e.code, e.path) not in known]


def _stands(error: SpecError, refused: list[SpecError], paths: list[str]) -> bool:
    """Whether fixing what was refused would leave this error where it is."""
    path = error.path
    if any(_within(path, p) or _within(p, path) for p in paths):
        return False
    if path in _NAMES:
        return True
    if "viz_type" in paths or "backend" in paths:
        return False  # another chart may well accept it
    if path in _FLAGS or error.code == Code.CHANNEL_NOT_SUPPORTED:
        return True
    if all(p.startswith(("style.", "output.")) or p in ("style", "output") for p in paths):
        # nothing about the data was refused; only the palette bears on it
        return error.code != Code.CARDINALITY_TOO_HIGH or path != "encoding.color.field"

    # a key nobody knows, at a level where it may be a misspelled channel or
    # one of the flat dialect's shortcuts for any of them
    unknown = [e.path for e in refused if e.code == Code.UNKNOWN_FIELD]
    if any("." not in p for p in unknown):
        return False
    if error.code == Code.MISSING_CHANNEL:
        return not any(p.count(".") == 1 and p.startswith("encoding.") for p in unknown)
    if error.code not in _OF_A_CHANNEL:
        return False
    part = _channel_of(path)
    return part is not None and not any(_within(p, part) for p in paths)


def _within(path: str, parent: str) -> bool:
    return path == parent or path.startswith((f"{parent}.", f"{parent}["))


def _channel_of(path: str) -> str | None:
    """`encoding.y` for `encoding.y.type`; all of `layers` for one of them, since
    dropping a refused layer renumbers the others."""
    if path.startswith("encoding."):
        return ".".join(path.split(".")[:2])
    return "layers" if path.startswith("layers[") else None


def _missing_columns(canonical: dict, columns: list) -> list[SpecError]:
    """Read from the contract as written: a column that does not exist is wrong
    whatever else is wrong around it."""
    viz = canonical.get("viz_type")
    cap = CAPABILITIES.get(viz) if isinstance(viz, str) else None
    named: list[tuple[str, Any]] = []
    encoding = canonical.get("encoding")
    for role in Spec.model_fields["encoding"].annotation.model_fields:
        if isinstance(encoding, dict) and (cap is None or role in cap.channels):
            named.append((f"encoding.{role}.field", encoding.get(role)))
    data = canonical.get("data")
    filters = data.get("filters") if isinstance(data, dict) else None
    for i, item in enumerate(filters if isinstance(filters, list) else []):
        named.append((f"data.filters[{i}].field", item if isinstance(item, dict) else None))
    layers = canonical.get("layers")
    for i, layer in enumerate(layers if isinstance(layers, list) else []):
        named.append((f"layers[{i}].y.field",
                      layer.get("y") if isinstance(layer, dict) else None))

    out = []
    for path, part in named:
        name = part.get("field", part.get("column")) if isinstance(part, dict) else part
        if isinstance(name, str) and name not in columns:
            out.append(column_error(name, columns, path))
    return out
