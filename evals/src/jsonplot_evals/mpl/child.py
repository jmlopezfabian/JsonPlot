"""Run one piece of model code and describe what it drew. Runs inside the sandbox.

Copied into an empty temp directory next to `code.py` and `df.pkl`, so it imports
nothing from this repository. It writes `result.json`: the status, the traceback,
and every figure as a list of marks (bars, lines, points, fills, boxes, ...).
The description is data only; nothing is judged here.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
import traceback
import warnings

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
from matplotlib import collections as mcoll                      # noqa: E402
from matplotlib import colors as mcolors                         # noqa: E402
from matplotlib import dates as mdates                           # noqa: E402
from matplotlib import patches as mpatches                       # noqa: E402
from matplotlib.axes import Axes                                 # noqa: E402
from matplotlib.container import BarContainer, ErrorbarContainer  # noqa: E402

MAX_POINTS = 6000


# -- recording what the statistical calls were given -------------------------
#
# A box or a histogram is a summary by the time it is drawn. What matters is the
# data it summarized, so the calls that do the summarizing are noted.

def _numbers(values) -> list:
    arr = np.asarray(pd.Series(np.asarray(values).ravel()).dropna())
    if arr.dtype.kind not in "iufb":
        return []
    return [round(float(v), 9) for v in arr[:MAX_POINTS]]


def _record(ax, kind: str, entry: dict, artists=()) -> None:
    ax.__dict__.setdefault("_drawn", []).append({"kind": kind, **entry})
    ax.__dict__.setdefault("_skip", set()).update(id(a) for a in artists)


_bxp, _hist = Axes.bxp, Axes.hist


def bxp(self, bxpstats, positions=None, *args, **kwargs):
    stats = list(bxpstats)
    out = _bxp(self, stats, positions, *args, **kwargs)
    horizontal = (kwargs.get("orientation") == "horizontal"
                  or kwargs.get("vert") is False
                  or (len(args) > 1 and args[1] is False))
    where = positions if positions is not None else range(1, len(stats) + 1)
    for s, pos in zip(stats, np.atleast_1d(np.asarray(list(where), dtype=float))):
        _record(self, "box", {"pos": float(pos), "horizontal": bool(horizontal),
                              "q1": float(s["q1"]), "med": float(s["med"]),
                              "q3": float(s["q3"])})
    _record(self, "none", {}, [a for group in out.values() for a in group])
    return out


def hist(self, x, bins=None, *args, **kwargs):
    out = _hist(self, x, bins, *args, **kwargs)
    n, edges, patches = out
    if isinstance(x, np.ndarray) and x.ndim == 2:
        datasets = [x[:, i] for i in range(x.shape[1])]
    elif isinstance(x, (list, tuple)) and len(x) and np.iterable(x[0]):
        datasets = list(x)
    else:
        datasets = [x]
    groups = patches if len(datasets) > 1 else [patches]
    for data, group in zip(datasets, groups):
        items = list(group) if np.iterable(group) else [group]
        face = items[0].get_facecolor() if items else (0, 0, 0, 0)
        label = items[0].get_label() if items else ""
        container = [c for c in self.containers
                     if items and getattr(c, "patches", None) and c.patches[0] is items[0]]
        if container:
            label = container[0].get_label()
        if not _numbers(data):        # counting categories: the bars say it all
            continue
        _record(self, "hist", {"values": _numbers(data), "bins": len(edges) - 1,
                               "color": _color(face), "label": str(label),
                               "weighted": kwargs.get("weights") is not None},
                items)
    return out


Axes.bxp, Axes.hist = bxp, hist


# -- reading the figure back -------------------------------------------------

def _color(c) -> str:
    try:
        return mcolors.to_hex(c, keep_alpha=False)
    except Exception:
        return ""


def _value(v):
    """One coordinate as JSON: a number, or an ISO date."""
    if isinstance(v, pd.Period):
        v = v.start_time
    if isinstance(v, (pd.Timestamp, dt.datetime, dt.date, np.datetime64)):
        stamp = pd.Timestamp(v)
        return None if pd.isna(stamp) else stamp.isoformat()
    if isinstance(v, str):
        return v
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    return None if not math.isfinite(f) else float(f"{f:.10g}")


class _Axis:
    """How to read a coordinate on one axis: a category, a date or a number."""

    def __init__(self, ax, axis):
        self.ax, self.axis = ax, axis
        converter = type(axis.get_converter()).__name__ if axis.get_converter() else ""
        mapping = getattr(axis.units, "_mapping", None)
        self.categories = {v: k for k, v in mapping.items()} if mapping else None
        formatter = type(axis.get_major_formatter()).__name__
        freq = getattr(ax, "freq", None) if axis is ax.xaxis else None
        self.freq = freq if formatter.startswith("TimeSeries") or converter.startswith(
            "Period") else None
        self.dates = not self.freq and (
            "Date" in converter or "Datetime" in converter
            or isinstance(axis.get_major_formatter(),
                          (mdates.DateFormatter, mdates.AutoDateFormatter,
                           mdates.ConciseDateFormatter)))
        self.ticks = {}
        # from the formatter, not the labels: on a shared axis the upper charts
        # hide theirs, and the reader still has them from the lower ones
        locs = axis.get_majorticklocs()
        for loc, text in zip(locs, axis.get_major_formatter().format_ticks(locs)):
            if text:
                self.ticks[round(float(loc), 6)] = text
        self.named = formatter in ("FixedFormatter", "FuncFormatter", "IndexFormatter")

    def number(self, v: float):
        """A position in data coordinates, as what it stands for."""
        v = float(v)
        if self.categories is not None:
            return self.categories.get(int(round(v)), _value(v))
        if self.freq:
            try:
                return pd.Period(ordinal=int(round(v)), freq=self.freq).start_time.isoformat()
            except Exception:
                return _value(v)
        if self.dates:
            try:
                return mdates.num2date(v).replace(tzinfo=None).isoformat()
            except Exception:
                return _value(v)
        return _value(v)

    def label(self, v: float):
        """The tick label at a position, where the axis names its positions."""
        return self.ticks.get(round(float(v), 6))

    def raw(self, values) -> list:
        """Data as the artist holds it: dates, strings, periods or numbers."""
        out = []
        arr = list(values) if not isinstance(values, np.ndarray) else values
        for v in arr[:MAX_POINTS]:
            if isinstance(v, (str, pd.Period, pd.Timestamp, dt.date, np.datetime64)):
                out.append(_value(v))
            else:
                out.append(self.number(v))
        return out

    def describe(self) -> dict:
        return {"label": self.axis.get_label_text(), "scale": self.axis.get_scale(),
                "ticks": [[k, v] for k, v in sorted(self.ticks.items())][:200],
                "inverted": bool(self.axis.get_inverted())}


def _bar(patch, x: _Axis, y: _Axis, horizontal, label, group) -> dict | None:
    x0, y0 = patch.get_x(), patch.get_y()
    w, h = patch.get_width(), patch.get_height()
    if not all(map(math.isfinite, (x0, y0, w, h))):
        return None
    cat, base = (y, y0) if horizontal else (x, x0)
    thick = h if horizontal else w
    centre = base + thick / 2
    mark = {"kind": "bar", "horizontal": bool(horizontal),
            "lo": _value(base), "hi": _value(base + thick),
            "pos": _value(centre),
            "at": cat.number(centre),
            "tick": cat.label(centre),
            "start": cat.number(base),
            "value": _value(w if horizontal else h),
            "bottom": _value(x0 if horizontal else y0),
            "color": _color(patch.get_facecolor()),
            "edge": _color(patch.get_edgecolor()),
            "label": label, "group": group}
    if mark["tick"] is None:
        # align='edge', or grouped bars around one tick: the nearest named tick
        near = [(abs(k - centre), v) for k, v in cat.ticks.items()
                if abs(k - centre) <= max(abs(thick) * 2.6, 0.5)]
        mark["near"] = min(near)[1] if near else None
    return mark


def _fill(vertices, x: _Axis, y: _Axis, color, label) -> dict | None:
    """A filled region as (position, bottom, top) along x."""
    v = np.asarray(vertices, dtype=float)
    v = v[np.isfinite(v).all(axis=1)]
    if len(v) < 3:
        return None
    levels: dict[float, list[float]] = {}
    for px, py in v:
        levels.setdefault(round(px, 6), []).append(py)
    xs = sorted(levels)[:MAX_POINTS]
    return {"kind": "fill", "x": [x.number(k) for k in xs],
            "lo": [_value(min(levels[k])) for k in xs],
            "hi": [_value(max(levels[k])) for k in xs],
            "verts": [[_value(a), _value(b)] for a, b in v[:: max(1, len(v) // 1200)]],
            "color": color, "label": label}


def _axes(ax) -> dict:
    x, y = _Axis(ax, ax.xaxis), _Axis(ax, ax.yaxis)
    skip = ax.__dict__.get("_skip", set())
    marks = [dict(m) for m in ax.__dict__.get("_drawn", []) if m["kind"] != "none"]
    for container in ax.containers:
        if isinstance(container, ErrorbarContainer):
            line, caps, bars = container.lines
            skip.update(id(a) for a in [*caps, *bars])
        if isinstance(container, BarContainer):
            errorbar = getattr(container, "errorbar", None)
            if errorbar is not None:
                _, caps, bars = errorbar.lines
                skip.update(id(a) for a in [errorbar.lines[0], *caps, *bars] if a)

    seen: set[int] = set(skip)
    for group, container in enumerate(c for c in ax.containers
                                      if isinstance(c, BarContainer)):
        label = str(container.get_label())
        horizontal = getattr(container, "orientation", None) == "horizontal"
        for patch in container.patches:
            if id(patch) in seen or not patch.get_visible():
                continue
            seen.add(id(patch))
            mark = _bar(patch, x, y, horizontal, label, group)
            if mark:
                marks.append(mark)

    for patch in ax.patches:
        if id(patch) in seen or not patch.get_visible():
            continue
        if not patch.get_transform().contains_branch(ax.transData):
            continue
        label = str(patch.get_label())
        if isinstance(patch, mpatches.Rectangle):
            mark = _bar(patch, x, y, False, label, -1)
            if mark:
                mark["loose"] = True
                marks.append(mark)
        elif isinstance(patch, mpatches.Wedge):
            marks.append({"kind": "wedge", "value": _value(patch.theta2 - patch.theta1),
                          "label": label})
        elif isinstance(patch, mpatches.StepPatch):
            values, edges, _ = patch.get_data()
            marks.append({"kind": "stairs", "values": [_value(v) for v in values],
                          "edges": [_value(v) for v in edges], "label": label})
        elif isinstance(patch, (mpatches.Polygon, mpatches.PathPatch)):
            verts = patch.get_path().vertices
            if isinstance(patch, mpatches.Polygon):
                verts = patch.get_xy()
            mark = _fill(verts, x, y, _color(patch.get_facecolor()), label)
            if mark:
                marks.append(mark)

    for line in ax.lines:
        if id(line) in seen or not line.get_visible():
            continue
        # axhline, axvline and annotations are decoration, not data
        if not (line.get_transform() == ax.transData):
            continue
        xs, ys = line.get_xdata(orig=True), line.get_ydata(orig=True)
        if np.ndim(xs) == 0 or len(xs) == 0:
            continue
        xv, yv = x.raw(xs), y.raw(ys)
        marks.append({"kind": "line", "x": xv, "y": yv,
                      "xticks": _labels(x, line.get_xdata(orig=False), len(xv)),
                      "linestyle": str(line.get_linestyle()),
                      "dash": repr(getattr(line, "_unscaled_dash_pattern", "")),
                      "marker": str(line.get_marker()),
                      "color": _color(line.get_color()), "label": str(line.get_label())})

    for coll in ax.collections:
        if id(coll) in seen or not coll.get_visible():
            continue
        label = str(coll.get_label())
        if isinstance(coll, mcoll.QuadMesh):
            coords = coll.get_coordinates()
            rows, cols = coords.shape[0] - 1, coords.shape[1] - 1
            values = np.ma.filled(np.ma.asarray(coll.get_array(), dtype=float),
                                  np.nan).reshape(rows, cols)
            if values.size <= MAX_POINTS:
                mid_x = (coords[0, :-1, 0] + coords[0, 1:, 0]) / 2
                mid_y = (coords[:-1, 0, 1] + coords[1:, 0, 1]) / 2
                marks.append(_grid(values, mid_x, mid_y, x, y))
            else:
                marks.append({"kind": "mesh", "size": int(values.size)})
        elif isinstance(coll, mcoll.PolyCollection) and not _is_scatter(coll):
            for i, path in enumerate(coll.get_paths()):
                faces = coll.get_facecolor()
                face = _color(faces[i % len(faces)]) if len(faces) else ""
                mark = _fill(path.vertices, x, y, face, label)
                if mark:
                    mark["violin"] = type(coll).__name__
                    marks.append(mark)
        elif isinstance(coll, mcoll.LineCollection):
            segments = coll.get_segments()
            marks.append({"kind": "segments", "n": len(segments),
                          "segments": [[[x.number(a), y.number(b)] for a, b in s[:4]]
                                       for s in segments[:600]], "label": label})
        elif isinstance(coll, mcoll.PathCollection):
            coll.update_scalarmappable()
            offsets = np.ma.filled(np.ma.asarray(coll.get_offsets(), dtype=float),
                                   np.nan)[:MAX_POINTS]
            if not len(offsets):
                continue
            faces = coll.get_facecolor()
            edges = coll.get_edgecolor()
            colors = faces if len(faces) else edges
            array = coll.get_array()
            paths = coll.get_paths()
            marks.append({
                "kind": "points",
                "x": [x.number(v) for v in offsets[:, 0]],
                "y": [y.number(v) for v in offsets[:, 1]],
                "colors": [_color(c) for c in colors[:MAX_POINTS]],
                "array": None if array is None else
                [_value(v) for v in np.ma.filled(np.ma.asarray(array, dtype=float),
                                                 np.nan).ravel()[:MAX_POINTS]],
                "sizes": [_value(s) for s in coll.get_sizes()[:MAX_POINTS]],
                "paths": [hash(np.round(p.vertices, 3).tobytes()) % 100000
                          for p in paths[:MAX_POINTS]],
                "label": label})

    for image in ax.images:
        values = np.ma.filled(np.ma.asarray(image.get_array(), dtype=float), np.nan)
        if values.ndim == 2 and values.size <= MAX_POINTS:
            left, right, bottom, top = image.get_extent()
            rows, cols = values.shape
            mid_x = left + (np.arange(cols) + 0.5) * (right - left) / cols
            first, last = (top, bottom) if image.origin == "upper" else (bottom, top)
            mid_y = first + (np.arange(rows) + 0.5) * (last - first) / rows
            marks.append(_grid(values, mid_x, mid_y, x, y))
        else:
            marks.append({"kind": "mesh", "size": int(values.size)})

    legend = ax.get_legend()
    box = ax.get_position()
    spec = ax.get_subplotspec()
    return {
        "title": " ".join(t for t in (ax.get_title(loc=k) for k in
                                      ("left", "center", "right")) if t),
        "x": x.describe(), "y": y.describe(),
        "position": [round(float(v), 3) for v in box.bounds],
        "gridcols": spec.get_gridspec().ncols if spec is not None else None,
        "legend": _legend(legend),
        "visible": bool(ax.get_visible() and ax.axison),
        "colorbar": hasattr(ax, "_colorbar"),
        "texts": [t.get_text() for t in ax.texts][:50],
        "marks": marks,
    }


def _labels(x: _Axis, positions, n):
    """The tick label under each x of a line, where the axis names them."""
    try:
        values = np.asarray(x.axis.convert_units(positions), dtype=float)
    except Exception:
        return None
    out = [x.label(v) for v in values[:n]]
    return out if any(out) else None


def _grid(values, mid_x, mid_y, x: _Axis, y: _Axis) -> dict:
    return {"kind": "grid",
            "x": [x.label(v) or x.number(v) for v in mid_x],
            "y": [y.label(v) or y.number(v) for v in mid_y],
            "values": [[_value(v) for v in row] for row in values]}


def _is_scatter(coll) -> bool:
    return isinstance(coll, mcoll.PathCollection)


def _legend(legend) -> list:
    if legend is None:
        return []
    handles = getattr(legend, "legend_handles", None) or getattr(legend, "legendHandles", [])
    out = []
    for handle, text in zip(handles, legend.get_texts()):
        color, style, marker = "", "", ""
        for getter in ("get_facecolor", "get_color"):
            if hasattr(handle, getter):
                value = np.asarray(getattr(handle, getter)(), dtype=object)
                try:
                    color = _color(value[0] if value.ndim == 2 else getattr(handle, getter)())
                except Exception:
                    color = ""
                if color:
                    break
        if hasattr(handle, "get_linestyle"):
            style = str(handle.get_linestyle())
        if hasattr(handle, "get_marker"):
            marker = str(handle.get_marker())
        out.append({"label": text.get_text(), "color": color, "linestyle": style,
                    "marker": marker})
    return out


def describe(figures) -> list[dict]:
    out = []
    for fig in figures:
        fig.canvas.draw()                      # tick labels exist only after this
        axes = [a for a in fig.axes]
        twins = []
        for a in axes:
            twins.append([j for j, b in enumerate(axes)
                          if b is not a and np.allclose(a.get_position().bounds,
                                                        b.get_position().bounds)])
        out.append({
            "suptitle": fig._suptitle.get_text() if fig._suptitle else "",
            "supx": fig._supxlabel.get_text() if getattr(fig, "_supxlabel", None) else "",
            "supy": fig._supylabel.get_text() if getattr(fig, "_supylabel", None) else "",
            "legend": [e for leg in fig.legends for e in _legend(leg)],
            "axes": [{**_axes(a), "twins": t} for a, t in zip(axes, twins)],
        })
    return out


# -- running the code --------------------------------------------------------

def limits(cpu: int) -> None:
    import resource

    for kind, value in ((resource.RLIMIT_CPU, cpu), (resource.RLIMIT_FSIZE, 50_000_000),
                        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 256)):
        resource.setrlimit(kind, (value, value))


def run(code: str, df: pd.DataFrame, png: str | None = None) -> dict:
    """Execute `code` with `df` in scope. Only ever call this inside the sandbox."""
    warnings.simplefilter("ignore")
    # a script that closes its figures would leave nothing to read
    plt.close = lambda *a, **k: None
    scope = {"__name__": "__main__", "df": df}
    try:
        exec(compile(code, "answer.py", "exec"), scope)
        figures = [plt.figure(n) for n in plt.get_fignums()]
        described = describe(figures)
    except BaseException as exc:            # SystemExit included: it is an outcome
        tb = traceback.extract_tb(exc.__traceback__)
        start = next((i for i, f in enumerate(tb) if f.filename == "answer.py"), 0)
        text = "".join(traceback.format_list(tb[start:])) if tb[start:] else ""
        text += "".join(traceback.format_exception_only(type(exc), exc))
        return {"status": "error", "error": text[-4000:], "figures": []}
    if png and figures:
        for i, fig in enumerate(figures):
            try:
                fig.savefig(png.format(i), dpi=70, bbox_inches="tight")
            except Exception:
                pass
    return {"status": "ok", "error": "", "figures": described}


def main() -> None:
    limits(int(sys.argv[1]))
    with open("code.py", encoding="utf-8") as fh:
        code = fh.read()
    df = pd.read_pickle("df.pkl")            # written by the parent, before any code
    result = run(code, df, png="figure{}.png")
    with open("result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh)


if __name__ == "__main__":
    main()
