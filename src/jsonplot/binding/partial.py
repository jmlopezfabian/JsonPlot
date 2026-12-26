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
#: Judged by nothing but their own value.
_NAMES = frozenset({"style.theme", "style.palette"})
#: Judged by that and the chart type, when no data is involved.
_FLAGS = frozenset({"style.stacked", "style.orientation", "style.annotate", "style.figsize"})
#: About one channel and the type of its column, not the rows that get drawn.
_OF_A_CHANNEL = frozenset({Code.TYPE_MISMATCH, Code.AGGREGATE_INVALID,
                           Code.CHANNEL_NOT_SUPPORTED})


def further_errors(raw: Any, refused: list[SpecError],
                   df: pd.DataFrame | None) -> list[SpecError]:
    """The errors `refused` was hiding, without those it may have caused."""
    canonical = _canonical(raw, refused)
    if canonical is None:
        return []
    out = [] if df is None else _missing_columns(canonical, list(df.columns))
    spec = readable(raw, refused)
    if spec is not None:
        without_data = check_without_data(spec)
        found = without_data if df is None else bind(spec, df)[1]
        # those of `data` and `layers` are above, numbered as they were written
        out += [e for e in found
                if (e.path.startswith("encoding.") and e not in out
                    if e.code == Code.COLUMN_NOT_FOUND
                    else _stands(e, refused, without_data))]
    known = {(e.code, e.path) for e in refused}
    return [e for e in out if (e.code, e.path) not in known]


def readable(raw: Any, refused: list[SpecError]) -> Spec | None:
    """What can be read of a contract without its refused parts. Not to be drawn."""
    if isinstance(raw, Spec):
        return raw
    canonical = _canonical(raw, refused)
    return None if canonical is None else salvage(canonical)


def _canonical(raw: Any, refused: list[SpecError]) -> dict | None:
    return None if any(e.code in _FATAL for e in refused) else canonical_dict(raw)


def _stands(error: SpecError, refused: list[SpecError],
            without_data: list[SpecError]) -> bool:
    """Whether fixing what was refused would leave this error where it is.

    When in doubt it is dropped: the next call will report it if it is real.
    """
    path, paths = error.path, [e.path for e in refused]
    if any(_within(path, p) or _within(p, path) for p in paths):
        return False
    if path in _NAMES:
        return True
    if "viz_type" in paths or "backend" in paths:
        return False  # another chart may well accept it
    if path in _FLAGS and error in without_data:
        return True
    # a histogram takes a `y` that counts, and the `count` may be what was refused
    if error.code == Code.CHANNEL_NOT_SUPPORTED and path != "encoding.y":
        return True
    # losing an item of a list renumbers the others, and an item that lost its
    # `axis` is judged on the wrong one
    for block in ("layers", "style.reference_lines"):
        if _within(path, block) and any(_within(p, block) for p in paths):
            return False
    # a key nobody knows may be a misspelled channel, or an option written in the
    # wrong block: only inside a channel is it clear what it is about
    unknown = [p for e, p in zip(refused, paths) if e.code == Code.UNKNOWN_FIELD]
    if any(not p.startswith("encoding.") or p.count(".") == 1 for p in unknown):
        return False
    if all(_within(p, "style") or _within(p, "output") for p in paths):
        # nothing about the data was refused; only the palette bears on it
        return (error.code != Code.CARDINALITY_TOO_HIGH or path != "encoding.color.field"
                or not {"style", "style.palette"} & set(paths))
    if error.code == Code.MISSING_CHANNEL:
        return not unknown
    if error.code not in _OF_A_CHANNEL or any(_within(p, "data") for p in paths):
        return False
    if _within(path, "layers"):
        return True
    if not path.startswith("encoding."):
        return False
    role = path.split(".")[1]
    # the Vega-Lite dialect tells which of x and y is the measure from both
    together = ("x", "y") if role in ("x", "y") else (role,)
    return not any(_within(p, f"encoding.{r}") for p in paths for r in together)


def _within(path: str, parent: str) -> bool:
    return path == parent or path.startswith((f"{parent}.", f"{parent}["))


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
