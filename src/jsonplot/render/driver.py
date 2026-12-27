"""Stages 5 and 6: figure, facets, decoration and output.

Everything that is the same for every chart type lives here — axes, grid,
labels, legend, facets — so a renderer only has to draw marks.
"""

from __future__ import annotations

import base64
import io
import math
import os
import sys

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter

from ..binding.binder import BoundSpec
from ..binding.errors import SpecErrorGroup
from ..binding.options import right_axis, side_by_side
from ..theme import themes
from ..transform.pipeline import build_layer_frames
from . import layers as layering
from . import mpl as _mpl_renderers  # noqa: F401  (registers the renderers)
from . import sns as _sns_renderers  # noqa: F401  (optional)
from .base import RenderContext
from .mpl._shared import fmt_number, tick_labels
from .registry import get_renderer

matplotlib.use("Agg", force=False)
import matplotlib.pyplot as plt  # noqa: E402

#: Above this many series the legend moves outside, to the right; below, on top.
LEGEND_INLINE_MAX = 4
#: Past this magnitude the axis switches to compact notation (12k, 3.4M).
COMPACT_ABOVE = 10_000


#: Who calls `savefig` for a frame or a page, and counts on the size of the canvas.
#: Not all of `matplotlib.backends`: the save button of a window is there too.
_CANVAS_CALLERS = ("matplotlib.animation", "matplotlib.backends.backend_pdf",
                   "matplotlib.backends.backend_pgf")


class ChartFigure(Figure):
    """A Figure that `savefig` does not crop.

    The title sits on the top edge and a legend at the right is outside the
    canvas, so the image is fitted to what was drawn, as every output of this
    package already is. Pass `bbox_inches=None` for the exact canvas, for
    instance when saving the frames of a video one by one: each would otherwise
    be fitted to its own content. Raw pixels are always the exact canvas, and
    matplotlib's animations and `PdfPages` work as with any other figure.
    """

    def savefig(self, fname, **kwargs):
        if "bbox_inches" not in kwargs:
            if _is_raw(fname, kwargs):
                kwargs["bbox_inches"] = None
            elif not self._is_a_frame_or_page(sys._getframe(1)):
                kwargs["bbox_inches"] = "tight"
        if kwargs.get("bbox_inches", "") is None:
            # to matplotlib None means "whatever rcParams says", which may be tight
            with matplotlib.rc_context({"savefig.bbox": None}):
                return super().savefig(fname, **kwargs)
        return super().savefig(fname, **kwargs)

    def _is_a_frame_or_page(self, caller) -> bool:
        """Told by who is asking, because what they pass looks the same: an embedded
        animation saves each frame as a png to a buffer, like anyone would."""
        # `Animation.save` marks the canvas, whoever wrote the movie writer
        return (getattr(self.canvas, "_is_saving", False)
                or caller.f_globals.get("__name__") in _CANVAS_CALLERS)


def _is_raw(fname, kwargs: dict) -> bool:
    """Raw pixels carry no size of their own: whoever reads them has to know it."""
    suffix = (os.path.splitext(os.fspath(fname))[1]
              if isinstance(fname, (str, os.PathLike)) else "")
    form = kwargs.get("format") or suffix[1:] or matplotlib.rcParams["savefig.format"]
    return form.lower() in ("raw", "rgba")


def render(bound: BoundSpec, pf: pd.DataFrame):
    """BoundSpec + plot frame -> matplotlib.figure.Figure."""
    renderer, err = get_renderer(bound.viz_type, bound.spec.backend)
    if renderer is None:
        raise SpecErrorGroup([err])

    style = bound.style
    frames = build_layer_frames(bound, pf)
    pf = _series_labels(bound, pf)
    with themes.applied(style.theme):
        mode = themes.mode_of(style.theme)
        ctx = RenderContext.build(bound, pf, mode)
        if bound.layers:  # every mark needs a name once they share the chart
            ctx.label = layering.labels(bound)[0]
            ctx.bar_slot = layering.bar_slots(bound)[0]
        facets = _facet_values(pf)
        right = None

        fig, axes = _make_axes(style, facets, bound)
        try:
            facet = bound.spec.encoding.facet
            for ax, value in zip(axes, facets or [None]):
                sub = pf if value is None else pf[pf["facet"] == value]
                renderer.draw(ax, ctx.subset(sub))
                _drop_axes_legend(ax)
                right = (layering.draw(ax, ctx.subset(sub), frames)
                         if bound.layers else None)
                _decorate_axes(ax, bound, single=not facets, faceted=bool(facets))
                if value is not None:
                    ax.set_title(f"{facet.title}: {value}" if facet.title
                                 else str(value), fontsize=11)

            if right is not None:
                _decorate_right(right, bound)
            # once every facet is drawn, so shared limits have settled
            for ax in axes:
                _limits(ax, bound)
                _reference_lines(ax, bound)
            if right is not None:
                layering.grid_behind(axes[0], right, style.grid)

            _shared_labels(fig, axes, bound, facets)
            _header(fig, [*axes, right] if right is not None else axes, bound,
                    faceted=bool(facets))
            renderer.finish(fig, axes, ctx)
            _plain_text(fig)
            fig.set_dpi(bound.spec.output.dpi)
        except BaseException:
            close(fig)  # a half-drawn figure has no other owner
            raise
    return fig


# --------------------------------------------------------------------------


def close(fig) -> None:
    """Drop a figure from pyplot's registry."""
    plt.close(fig)


def _series_labels(bound: BoundSpec, pf: pd.DataFrame) -> pd.DataFrame:
    """Dates used to tell series or facets apart, written the way an axis would."""
    for role in ("color", "style", "facet"):
        ch = bound.get(role)
        if (ch is not None and ch.type != "quantitative" and role in pf.columns
                and pd.api.types.is_datetime64_any_dtype(pf[role])):
            pf = pf.assign(**{role: tick_labels(pf[role], ch)})
    return pf


def _plain_text(fig) -> None:
    """Read `$` as a dollar sign, not as matplotlib's formula delimiter.

    Every string here comes from the data or the contract, and "price ($) vs
    cost ($)" used to lose its dollars, or raise if what lay between them was
    not valid math. Ticks matplotlib writes itself are left alone: on a log
    axis they really are formulas.
    """
    own = {id(label)
           for ax in fig.axes for axis in (ax.xaxis, ax.yaxis)
           if axis.get_scale() != "linear"
           for label in axis.get_ticklabels(which="both")}
    for text in fig.findobj(Text):
        if id(text) not in own:
            text.set_parse_math(False)


def _facet_values(pf: pd.DataFrame) -> list:
    if "facet" not in pf.columns:
        return []
    return list(pd.Index(pf["facet"].drop_duplicates()))


def facet_columns(facet, n: int) -> int:
    """Columns in the grid of facets, never more than there are facets."""
    return min(facet.columns or 3, n)


def _make_axes(style, facets, bound):
    if not facets:
        fig, ax = plt.subplots(figsize=style.figsize, FigureClass=ChartFigure)
        return fig, [ax]

    facet_ch = bound.spec.encoding.facet
    ncols = facet_columns(facet_ch, len(facets))
    nrows = math.ceil(len(facets) / ncols)
    w, h = style.figsize
    # share_x and share_y are about channels; a rotated chart swaps the axes
    sharex, sharey = facet_ch.share_x, facet_ch.share_y
    if style.orientation == "horizontal":
        sharex, sharey = sharey, sharex
    fig, grid = plt.subplots(
        nrows, ncols, figsize=(w, h * nrows / max(1, min(2, nrows))),
        sharex=sharex, sharey=sharey, squeeze=False, FigureClass=ChartFigure,
    )
    flat = list(grid.ravel())
    for ax in flat[len(facets):]:
        ax.set_visible(False)  # empty grid cells are hidden, not left blank
    return fig, flat[:len(facets)]


def _drop_axes_legend(ax) -> None:
    """The driver places the legend, once for the whole figure.

    Some backends (seaborn) draw their own inside the axes; it is removed here,
    keeping the artist labels, which is what is actually needed.
    """
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()


def _decorate_axes(ax, bound: BoundSpec, single: bool, faceted: bool = False) -> None:
    style = bound.style
    horizontal = style.orientation == "horizontal"

    cap = bound.capability
    # a grid of cells has no gridlines of its own; its renderer handles the key
    if style.grid != "none" and not (cap.positional_x and cap.positional_y):
        # the grid is requested per role ("y" = the measure axis); when the
        # chart is rotated, the measure changes axis and the grid follows it
        axis = style.grid if not horizontal else {"x": "y", "y": "x"}.get(style.grid, style.grid)
        ax.grid(axis="both" if axis == "both" else axis, zorder=0)
        ax.set_axisbelow(True)   # the grid always sits behind the marks

    # the scale travels with the channel too when the chart is rotated
    setters = {"x": ax.set_yscale, "y": ax.set_xscale} if horizontal else \
              {"x": ax.set_xscale, "y": ax.set_yscale}
    for role, setter in setters.items():
        # read off the spec: a histogram's `y: count` is never bound
        ch = getattr(bound.spec.encoding, role)
        if ch and ch.scale and ch.scale != "linear":
            setter(ch.scale)

    _format_temporal(ax, bound, faceted)

    if single:
        x, y = _axis_labels(bound, horizontal)
        ax.set_xlabel(x)
        ax.set_ylabel(y)


def _physical(role: str, horizontal: bool) -> str:
    """The screen axis a channel is drawn along."""
    return {"x": "y", "y": "x"}[role] if horizontal else role


def _limits(ax, bound: BoundSpec) -> None:
    """The ranges the contract fixes, and number formats that suit the result.

    Fixing one end of an axis turns its autoscaling off, so doing it any earlier
    would hold a shared axis to the first facet's data.
    """
    horizontal = bound.style.orientation == "horizontal"
    for role in ("x", "y"):
        ch = getattr(bound.spec.encoding, role)
        if ch and ch.domain is not None:
            _set_domain(ax, _physical(role, horizontal), ch.domain)
    _format_magnitude(ax, bound, horizontal)


def _set_domain(ax, axis: str, domain) -> None:
    lo, hi = (None if v is None
              else mdates.date2num(pd.Timestamp(v)) if isinstance(v, str) else v
              for v in domain)
    (ax.set_xlim if axis == "x" else ax.set_ylim)(lo, hi)


def _decorate_right(ax, bound: BoundSpec) -> None:
    right = right_axis(bound.spec)
    if right["scale"] and right["scale"] != "linear":
        ax.set_yscale(right["scale"])
    if right["domain"] is not None:
        _set_domain(ax, "y", right["domain"])
    _compact(ax.yaxis, ax.get_ylim())


def _reference_lines(ax, bound: BoundSpec) -> None:
    """Dashed lines at the values asked for, the axis widened to show them."""
    lines = bound.style.reference_lines or []
    horizontal = bound.style.orientation == "horizontal"
    ink = matplotlib.rcParams["axes.labelcolor"]
    chip = {"boxstyle": "round,pad=0.15", "facecolor": ax.get_facecolor(),
            "edgecolor": "none", "alpha": 0.85}
    for line in lines:
        if side_by_side(bound.capability, line.axis):
            continue
        axis = _physical(line.axis, horizontal)
        value = (mdates.date2num(pd.Timestamp(line.value))
                 if isinstance(line.value, str) else line.value)
        channel = getattr(bound.spec.encoding, line.axis)
        _show(ax, axis, value, channel.domain if channel else None)
        draw = ax.axvline if axis == "x" else ax.axhline
        draw(value, color=ink, linewidth=1.2, linestyle=(0, (5, 3)), zorder=3.5)
        if not line.label:
            continue
        if axis == "x":  # upright line: the label hangs from the top
            ax.annotate(line.label, (value, 1.0), xycoords=ax.get_xaxis_transform(),
                        xytext=(4, -4), textcoords="offset points", va="top",
                        ha="left", fontsize=9, color=ink, bbox=chip, zorder=5)
        else:
            ax.annotate(line.label, (1.0, value), xycoords=ax.get_yaxis_transform(),
                        xytext=(-2, 3), textcoords="offset points", va="bottom",
                        ha="right", fontsize=9, color=ink, bbox=chip, zorder=5)


def _show(ax, axis: str, value: float, domain) -> None:
    """Widen the limits so a line at `value` is inside the plot, not on or past
    its edge. A bound the contract fixed stays where it is."""
    get, put = ((ax.get_xlim, ax.set_xlim) if axis == "x"
                else (ax.get_ylim, ax.set_ylim))
    scale = (ax.xaxis if axis == "x" else ax.yaxis).get_transform()
    limits = list(get())
    low, high = scale.transform(np.array(limits, dtype=float))
    at = scale.transform(np.array([value], dtype=float))[0]
    pad = 0.06 * (high - low)  # negative on an inverted axis, which works too
    fixed = [v is not None for v in domain] if domain else [False, False]
    changed = False
    for end, sign, edge in ((0, -1, low), (1, 1, high)):
        inside = (edge - at) * sign
        # zero on the baseline of a bar chart is already where it belongs
        if fixed[end] or inside * np.sign(pad) > abs(pad) or (value == 0 == limits[end]):
            continue
        limits[end] = float(scale.inverted().transform(np.array([at + sign * pad]))[0])
        changed = True
    if changed:
        put(*limits)


def _shared_labels(fig, axes, bound, facets) -> None:
    """With facets, the axis label is written once for the whole figure."""
    if not facets:
        return
    x, y = _axis_labels(bound, bound.style.orientation == "horizontal")
    if x:
        fig.supxlabel(x, fontsize=11, color=matplotlib.rcParams["axes.labelcolor"])
    if y:
        fig.supylabel(y, fontsize=11, color=matplotlib.rcParams["axes.labelcolor"])


def _label(bound: BoundSpec, role: str, override: str | None) -> str:
    if override is not None:
        return override
    ch = bound.get(role)
    if ch is None and bound.viz_type == "hist" and role == "y":
        y = bound.spec.encoding.y
        return (y and y.title) or "frequency"
    return ch.title if ch else ""


def _axis_labels(bound: BoundSpec, horizontal: bool) -> tuple[str, str]:
    """Labels for the physical axes.

    The contract talks about channels, not axes: in a horizontal chart the 'y'
    channel is drawn along the x axis, and its label has to travel with it.
    """
    style = bound.style
    x = _label(bound, "x", style.x_label)
    y = _label(bound, "y", style.y_label)
    return (y, x) if horizontal else (x, y)


def _format_temporal(ax, bound: BoundSpec, faceted: bool) -> None:
    """Readable dates, and few enough of them for the available width."""
    ch = bound.get("x")
    if ch is None or ch.type != "temporal" or bound.capability.positional_x:
        return
    locator = mdates.AutoDateLocator(minticks=2, maxticks=4 if faceted else 8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _format_magnitude(ax, bound: BoundSpec, horizontal: bool) -> None:
    """Compact notation on the measure axis: 650000 reads worse than 650k."""
    ch = bound.get("y")
    if ch is None or ch.type != "quantitative" or bound.capability.positional_y:
        return
    _compact(ax.xaxis if horizontal else ax.yaxis,
             ax.get_xlim() if horizontal else ax.get_ylim())


def _compact(axis, limits) -> None:
    lo, hi = limits
    if max(abs(lo), abs(hi)) < COMPACT_ABOVE:
        return
    axis.set_major_formatter(FuncFormatter(lambda v, _: fmt_number(v)))


def _header(fig, axes, bound: BoundSpec, faceted: bool = False) -> None:
    """Title, subtitle and legend share the top band.

    They are placed with a single descending cursor so they can never collide,
    which is what happens when each picks its own height independently.
    """
    style = bound.style
    ink = themes.THEMES.get(style.theme, themes.CLEAN)["axes.titlecolor"]
    y = 1.0

    if style.title:
        fig.suptitle(style.title, x=0.02, ha="left", fontsize=15,
                     fontweight="bold", y=y, color=ink)
        y -= 0.055
    if style.subtitle:
        fig.text(0.02, y, style.subtitle, ha="left", va="top", fontsize=11,
                 color=themes.INK_SOFT)
        y -= 0.05

    placement = _legend(fig, axes, bound, y)
    if placement == "top":
        y -= 0.06
    if y < 1.0:
        # with facets, room is also needed for each facet's own title
        reserve = 0.02 + (0.05 if faceted else 0.0)
        fig.subplots_adjust(top=max(0.6, y - reserve))


def _legend_title(bound: BoundSpec) -> str | None:
    """`style.legend_title`, else the title of the channel the legend explains."""
    encoding = bound.spec.encoding
    own = [ch.title for ch in (encoding.color, encoding.style) if ch is not None]
    return bound.style.legend_title or next((t for t in own if t), None)


def _legend(fig, axes, bound: BoundSpec, y: float) -> str | None:
    """Present whenever there are two or more series: identity is never
    carried by color alone."""
    style = bound.style
    if style.legend == "none":
        return None
    pairs: dict = {}
    for ax in axes:  # a series may be absent from any one facet
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label and not label.startswith("_"):
                pairs.setdefault(label, handle)
    if len(pairs) < 2:
        return None
    if bound.layers:  # base first, then the layers, whatever they are drawn as
        pairs = {name: pairs[name] for name in layering.labels(bound) if name in pairs}

    placement = style.legend
    if placement == "auto":
        placement = "top" if len(pairs) <= LEGEND_INLINE_MAX else "right"

    common = {"handles": list(pairs.values()), "labels": list(pairs.keys()),
              "title": _legend_title(bound), "frameon": False}
    if placement == "top":
        fig.legend(**common, loc="upper left", bbox_to_anchor=(0.02, y),
                   ncol=min(len(pairs), 4))
    else:
        # past the labels of a right-hand axis, when there is one
        x = 1.07 if any(la.axis == "right" for la in bound.layers) else 1.005
        fig.legend(**common, loc="upper left", bbox_to_anchor=(x, 0.95))
    return placement


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def export(fig, output):
    """Return the figure, or serialize it according to `output.format`."""
    if output.format == "figure":
        if output.transparent:  # it has to survive the caller's own savefig
            for patch in (fig.patch, *(ax.patch for ax in fig.axes)):
                patch.set_alpha(0.0)
        if output.path:
            # tight, or a legend placed beside the axes is cut off the file
            fig.savefig(output.path, dpi=output.dpi, transparent=output.transparent,
                        bbox_inches="tight")
        return fig

    buf = io.BytesIO()
    fig.savefig(buf, format=output.format if output.format != "base64" else "png",
                dpi=output.dpi, transparent=output.transparent, bbox_inches="tight")
    data = buf.getvalue()
    if output.path:
        with open(output.path, "wb") as fh:
            fh.write(data)
    if output.format == "svg":
        return data.decode("utf-8")
    if output.format == "base64":
        return base64.b64encode(data).decode("ascii")
    return data
