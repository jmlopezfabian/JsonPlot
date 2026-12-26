"""The public surface.

`plot` is the short path; `validate` and `inspect` are the path an agent takes
before drawing, because neither of them executes anything graphical.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .binding.binder import BoundSpec, bind, check_without_data
from .binding.dtypes import describe_column
from .binding.errors import SpecError, SpecErrorGroup
from .binding.partial import further_errors
from .render.driver import close, export, render
from .render.registry import available
from .spec.models import Output, Spec
from .spec.parse import parse_spec
from .transform.pipeline import build_layer_frames, build_plot_frame

__all__ = [
    "plot", "validate", "build_frame", "describe_dataframe", "inspect",
    "supported", "resolve",
]


def plot(spec: Any, df: pd.DataFrame, output: str | None = None) -> Any:
    """Contract + DataFrame -> figure.

    Returns a `matplotlib.figure.Figure` unless the contract (or the `output`
    argument) asks for another format. A file is written only when the contract
    names an `output.path` and `output` is not given. Raises `SpecErrorGroup` when the
    contract cannot be executed; its errors are JSON-serializable.
    """
    bound = resolve(spec, df)
    out = bound.spec.output
    if output is not None:
        # who asks for bytes gets bytes: a contract, often written by a model,
        # does not also get to choose a file to overwrite
        out = Output.model_validate({**out.model_dump(), "format": output, "path": None})
    fig = render(bound, build_plot_frame(bound))
    keep = False
    try:
        result = export(fig, out)
        keep = result is fig
        return result
    finally:
        # pyplot holds every figure it made; only the caller's one stays open
        if not keep:
            close(fig)


def validate(spec: Any, df: pd.DataFrame | None = None) -> list[SpecError]:
    """Check the contract without drawing anything.

    Returns a list of errors rather than the first one: an agent repairs better
    when it sees them together. When part of the contract is refused, the rest is
    still checked, and what may only follow from the refused part is left for
    the next call. Without `df` columns, types and values are not checked, so an
    empty list does not yet mean the chart can be drawn.
    """
    parsed, errors = parse_spec(spec)
    if errors or parsed is None:
        return errors + further_errors(spec, errors, df)
    if df is None:
        return check_without_data(parsed)
    _, bind_errors = bind(parsed, df)
    return bind_errors


def build_frame(spec: Any, df: pd.DataFrame) -> pd.DataFrame:
    """The plot frame: the exact data that will be drawn.

    It is the core's boundary, so it is also the place to check that a contract
    does what you think it does, without looking at a single pixel.

    With `layers` it is one long table: the base chart's rows with `layer` 0,
    then each layer's `x` and `y` with `layer` 1, 2, 3.
    """
    bound = resolve(spec, df)
    pf = build_plot_frame(bound)
    if not bound.layers:
        return pf
    frames = [pf, *build_layer_frames(bound, pf)]
    return pd.concat([f.assign(layer=i) for i, f in enumerate(frames)],
                     ignore_index=True)


def resolve(spec: Any, df: pd.DataFrame) -> BoundSpec:
    """Normalize, validate and bind. Raises `SpecErrorGroup` on failure."""
    parsed, errors = parse_spec(spec)
    if errors or parsed is None:
        raise SpecErrorGroup(errors + further_errors(spec, errors, df))
    bound, errors = bind(parsed, df)
    if errors or bound is None:
        raise SpecErrorGroup(errors)
    return bound


def describe_dataframe(df: pd.DataFrame, examples: int = 3) -> dict:
    """A DataFrame summary sized to fit in a prompt.

    Handing this to the agent before it writes the contract eliminates most
    COLUMN_NOT_FOUND errors at the root.
    """
    return {
        "n_rows": int(len(df)),
        "columns": {str(c): describe_column(df[c], examples) for c in df.columns},
    }


def inspect(spec: Any, df: pd.DataFrame) -> dict:
    """A full report on a contract: what was understood and what would be drawn.

    Meant for debugging and for an agent to correct itself: it returns the
    normalized spec, the errors, and a sample of the plot frame.
    """
    parsed, errors = parse_spec(spec)
    if parsed is None:
        errors = errors + further_errors(spec, errors, df)
    report: dict = {
        "valid": False,
        "canonical": parsed.model_dump(exclude_none=True) if parsed else None,
        "errors": [e.to_dict() for e in errors],
    }
    if parsed is None:
        return report

    bound, bind_errors = bind(parsed, df)
    report["errors"] += [e.to_dict() for e in bind_errors]
    if bound is None:
        return report

    pf = build_plot_frame(bound)
    report.update(
        valid=True,
        needs_aggregation=bound.needs_aggregation,
        channels={r: {"field": c.field, "type": c.type, "aggregate": c.aggregate,
                      "n_unique": c.n_unique} for r, c in bound.channels.items()},
        plot_frame={"n_rows": int(len(pf)), "columns": list(pf.columns),
                    "head": pf.head(5).to_dict("records")},
    )
    if bound.layers:
        report["layers"] = [
            {"viz_type": layer.viz_type, "axis": layer.axis, "field": layer.y.field,
             "aggregate": layer.y.aggregate, "n_rows": int(len(frame)),
             "head": frame.head(5).to_dict("records")}
            for layer, frame in zip(bound.layers, build_layer_frames(bound, pf))]
    return report


def supported() -> dict[str, list[str]]:
    """{viz_type: [backends]} — what this installation can draw."""
    return available()
