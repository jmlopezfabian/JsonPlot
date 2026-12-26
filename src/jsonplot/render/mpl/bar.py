"""Bars: grouped, stacked and horizontal."""

from __future__ import annotations

import numpy as np

from ...theme import themes
from ..base import RenderContext, Renderer
from ..registry import register
from . import _shared as sh


@register("bar", "matplotlib")
class BarRenderer(Renderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        cats = sh.categories(ctx.x_values(), "x")
        pos = sh.positions(cats)
        horizontal = ctx.style.orientation == "horizontal"

        if ctx.style.stacked and ctx.has_color:
            self._stacked(ax, ctx, cats, pos, horizontal)
        else:
            self._grouped(ax, ctx, cats, pos, horizontal)

        ticks = np.arange(len(cats))
        labels = sh.tick_labels(cats, ctx.channel("x"))
        if horizontal:
            ax.set_yticks(ticks, labels)
            ax.yaxis.set_inverted(True)  # first category on top, in every facet
        else:
            ax.set_xticks(ticks, labels)
            sh.rotate_if_crowded(ax, labels)

    # ----------------------------------------------------------------

    def _grouped(self, ax, ctx, cats, pos, horizontal) -> None:
        groups = list(ctx.groups())
        # beside the bars of a layer, the base chart is given its own slot
        slots = ([ctx.bar_slot] if ctx.bar_slot is not None
                 else sh.bar_slots(len(groups)))
        for (cat, part), (offset, width) in zip(groups, slots):
            xs = part["x"].map(pos).to_numpy(dtype=float) + offset
            ys = part["y"].to_numpy(dtype=float)
            color = ctx.color_for(cat) if cat is not None else ctx.base_color()
            label = str(cat) if cat is not None else ctx.label
            if horizontal:
                ax.barh(xs, ys, height=width, color=color, label=label, zorder=3)
            else:
                ax.bar(xs, ys, width=width, color=color, label=label, zorder=3)
            if ctx.style.annotate:
                sh.annotate_bars(ax, xs, ys, horizontal, themes.INK_SOFT)

    def _stacked(self, ax, ctx, cats, pos, horizontal) -> None:
        stack = sh.Stack(len(cats))
        for cat, part in ctx.groups():
            ys = (part.set_index("x")["y"]
                      .reindex(cats).fillna(0).to_numpy(dtype=float))
            xs = np.arange(len(cats))
            base = stack.push(ys)
            color = ctx.color_for(cat)
            # a sliver of surface between segments: separates them without
            # drawing a border
            edge = {"edgecolor": ax.get_facecolor(), "linewidth": 1.5}
            if horizontal:
                ax.barh(xs, ys, left=base, height=sh.GROUP_WIDTH, color=color,
                        label=str(cat), zorder=3, **edge)
            else:
                ax.bar(xs, ys, bottom=base, width=sh.GROUP_WIDTH, color=color,
                       label=str(cat), zorder=3, **edge)
            if ctx.style.annotate:
                sh.annotate_segments(ax, xs, ys, base, horizontal, themes.INK,
                                     themes.SURFACE)
