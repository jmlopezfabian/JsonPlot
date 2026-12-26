"""Heatmap: a grid of x by y cells shaded by the measure in `color`."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, Normalize, to_rgb
from matplotlib.ticker import FuncFormatter

from ...binding.binder import sort_role
from ...theme import palettes, themes
from ..base import RenderContext, Renderer
from ..registry import register
from . import _shared as sh


@register("heatmap", "matplotlib")
class HeatmapRenderer(Renderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        xs, ys = _order(ctx, "x"), _order(ctx, "y")
        at_x, at_y = sh.positions(xs), sh.positions(ys)
        cells = np.full((len(ys), len(xs)), np.nan)
        for x, y, value in zip(ctx.pf["x"], ctx.pf["y"], ctx.pf["color"]):
            cells[at_y[y], at_x[x]] = value

        cmap, norm = _scale(ctx)
        # the first row on top, as in a table; an empty cell shows the surface
        ax.imshow(np.ma.masked_invalid(cells), aspect="auto", cmap=cmap, norm=norm,
                  interpolation="nearest")
        labels = sh.tick_labels(xs, ctx.channel("x"))
        ax.set_xticks(np.arange(len(xs)), labels)
        ax.set_yticks(np.arange(len(ys)), sh.tick_labels(ys, ctx.channel("y")))
        _fit_x_labels(ax, labels)
        ax.grid(False)
        _separators(ax, ctx, len(xs), len(ys))
        for spine in ax.spines.values():
            spine.set_visible(False)

        if ctx.style.annotate:
            for (row, col), value in np.ndenumerate(cells):
                if np.isfinite(value):
                    ax.text(col, row, sh.fmt_number(value), ha="center", va="center",
                            fontsize=9, color=_ink(cmap(norm(value))))

    def finish(self, fig, axes, ctx: RenderContext) -> None:
        """One color bar for the whole figure: every facet shares the scale."""
        if ctx.style.legend == "none":
            return
        cmap, norm = _scale(ctx)
        fig.subplots_adjust(right=0.88)
        boxes = [ax.get_position() for ax in axes]
        bottom = min(box.y0 for box in boxes)
        top = max(box.y1 for box in boxes)
        cax = fig.add_axes([0.905, bottom, 0.018, top - bottom])
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax)
        bar.set_label(ctx.style.legend_title or ctx.channel("color").title)
        bar.outline.set_visible(False)
        if max(abs(norm.vmin), abs(norm.vmax)) >= 10_000:
            bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: sh.fmt_number(v)))


def _scale(ctx: RenderContext) -> tuple[Colormap, Normalize]:
    """The sequential ramp and its range, over every facet."""
    scheme = ctx.bound.spec.encoding.color.scheme or "blue"
    cmap = palettes.sequential_cmap(scheme)
    if isinstance(cmap, str):
        cmap = colormaps[cmap]
    values = ctx.full["color"].astype(float)
    return cmap, Normalize(values.min(), values.max())


def _order(ctx: RenderContext, role: str) -> list:
    """The categories of one side of the grid.

    Ascending, unless `data.sort` names this side or the measure: then the order
    the sorted frame delivers them in, so sorting by the measure puts the rows
    and columns holding the largest (or smallest) cell first.
    """
    facet = ctx.bound.spec.encoding.facet
    shared = facet is not None and (facet.share_x if role == "x" else facet.share_y)
    pf = ctx.full if shared else ctx.pf
    found = pd.Series(sh.categories(pf, role))
    sort = ctx.bound.spec.data.sort
    if sort is not None and sort_role(sort.by, ctx.bound.channels) in (role, "color"):
        return list(found)
    return list(found.sort_values(kind="stable"))


def _fit_x_labels(ax, labels) -> None:
    """Upright labels on narrow columns, and only every nth of them once even
    those would collide: a small facet has no room for eighteen dates."""
    inches = ax.get_position().width * ax.figure.get_figwidth() / max(len(labels), 1)
    if inches >= 0.45:
        sh.rotate_if_crowded(ax, labels)
        return
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(90)
    step = int(np.ceil(0.2 / inches))
    if step > 1:
        ax.set_xticks(np.arange(0, len(labels), step), labels[::step], rotation=90)


def _separators(ax, ctx: RenderContext, n_x: int, n_y: int) -> None:
    """An explicit `style.grid` draws lines between the cells; the default
    `grid: "y"` of every chart does not."""
    grid = ctx.style.grid
    if "grid" not in ctx.style.model_fields_set or grid == "none":
        return
    line = {"color": ax.get_facecolor(), "linewidth": 2}
    if grid in ("x", "both"):
        for i in range(1, n_x):
            ax.axvline(i - 0.5, **line)
    if grid in ("y", "both"):
        for i in range(1, n_y):
            ax.axhline(i - 0.5, **line)


def _ink(rgba) -> str:
    """Dark ink on light cells, white on dark ones."""
    r, g, b = to_rgb(rgba)
    return "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else themes.INK
