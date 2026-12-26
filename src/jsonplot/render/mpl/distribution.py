"""Distributions: histogram and box plot."""

from __future__ import annotations

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from ...theme import themes
from ...transform import ops
from ..base import RenderContext, Renderer
from ..registry import register
from . import _shared as sh


def hist_edges(ctx: RenderContext) -> np.ndarray:
    """One set of bin edges for every series, and for every facet that shares
    the x axis: bars of different widths cannot be compared."""
    ch = ctx.channel("x")
    values = ctx.x_values()["x"]
    if ch.type == "temporal":
        values = pd.Series(mdates.date2num(values))
    if ch.bin:
        return ops.bin_edges(values, ch.bin)
    return np.histogram_bin_edges(values.dropna(), bins="auto")


@register("hist", "matplotlib")
class HistRenderer(Renderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        groups = list(ctx.groups())
        temporal = ctx.channel("x").type == "temporal"
        values = [mdates.date2num(part["x"]) if temporal else part["x"].to_numpy()
                  for _, part in groups]
        labels = [str(cat) if cat is not None else None for cat, _ in groups]
        colors = [ctx.color_for(c) if c is not None else ctx.base_color()
                  for c, _ in groups]

        ax.hist(values, bins=hist_edges(ctx), color=colors, label=labels, zorder=3,
                histtype="bar" if len(values) == 1 else "barstacked",
                edgecolor=ax.get_facecolor(), linewidth=1.0)


@register("box", "matplotlib")
class BoxRenderer(Renderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        horizontal = ctx.style.orientation == "horizontal"
        if "x" in ctx.pf.columns:
            cats = sh.categories(ctx.x_values(), "x")
            labels = sh.tick_labels(cats, ctx.channel("x"))
            rows = [ctx.pf["x"] == c for c in cats]
        else:
            labels = [ctx.channel("y").title]
            rows = [pd.Series(True, index=ctx.pf.index)]

        series = ctx.series or [None]
        # side by side only if some category really holds several series; with
        # color naming the same column as x, each box stays on its own tick
        keys = [r for r in ("x", "facet") if r in ctx.full.columns]
        dodge = ctx.has_color and (
            ctx.full[keys + ["color"]].drop_duplicates().duplicated(keys).any()
            if keys else len(series) > 1)
        slots = sh.bar_slots(len(series) if dodge else 1)

        for i, cat in enumerate(series):
            offset, width = slots[i if dodge else 0]
            mine = True if cat is None else ctx.pf["color"] == cat
            data = [ctx.pf.loc[row & mine, "y"].dropna().to_numpy() for row in rows]
            at = [n + offset for n, values in enumerate(data) if len(values)]
            data = [values for values in data if len(values)]
            if data:
                width = width if dodge else 0.55
                self._boxes(ax, data, at, width, horizontal,
                            ctx.color_for(cat) if cat is not None else ctx.base_color(),
                            None if cat is None else str(cat))

        ticks = np.arange(len(labels))
        if horizontal:
            ax.set_yticks(ticks, labels)
            ax.set_ylim(-0.5, len(labels) - 0.5)
        else:
            ax.set_xticks(ticks, labels)
            ax.set_xlim(-0.5, len(labels) - 0.5)
        if not horizontal and (
            len(labels) > 8 or max((len(s) for s in labels), default=0) > 8
        ):
            for lbl in ax.get_xticklabels():
                lbl.set_rotation(30)
                lbl.set_ha("right")
                lbl.set_rotation_mode("anchor")

    def _boxes(self, ax, data, at, width, horizontal, color, label) -> None:
        bp = ax.boxplot(
            data, positions=at, patch_artist=True, manage_ticks=False,
            **_orientation(horizontal),
            widths=width, zorder=3,
            medianprops={"color": themes.INK, "linewidth": 1.6},
            whiskerprops={"color": themes.INK_SOFT, "linewidth": 1.0},
            capprops={"color": themes.INK_SOFT, "linewidth": 1.0},
            flierprops={"marker": "o", "markersize": 3.5, "alpha": 0.5,
                        "markerfacecolor": themes.INK_SOFT, "markeredgecolor": "none"},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.45)
            patch.set_edgecolor(color)
            patch.set_linewidth(1.2)
        if label is not None:
            bp["boxes"][0].set_label(label)


def _orientation(horizontal: bool) -> dict:
    """matplotlib 3.11 replaced `vert` with `orientation`."""
    if tuple(int(p) for p in matplotlib.__version__.split(".")[:2]) >= (3, 11):
        return {"orientation": "horizontal" if horizontal else "vertical"}
    return {"vert": not horizontal}
