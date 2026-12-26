"""Lines and areas."""

from __future__ import annotations

import numpy as np

from ...theme import themes
from ..base import RenderContext, Renderer
from ..registry import register
from . import _shared as sh

DASHES = ("-", "--", "-.", ":")


@register("line", "matplotlib")
class LineRenderer(Renderer):
    fill = False

    def draw(self, ax, ctx: RenderContext) -> None:
        cats = (sh.categories(ctx.x_values(), "x")
                if self.x_is_categorical(ctx) else None)
        styles = sh.categories(ctx.full if ctx.full is not None else ctx.pf, "style")

        for cat, part in ctx.groups():
            part = _left_to_right(part, cats)
            color = ctx.color_for(cat) if cat is not None else ctx.base_color()
            for dash_i, sub in _by_style(part, styles):
                xs = _xs(sub, cats)
                ys = sub["y"].to_numpy(dtype=float)
                label = _label(cat, sub, styles) or ctx.label
                ax.plot(xs, ys, color=color, linestyle=DASHES[dash_i % len(DASHES)],
                        label=label, zorder=3, solid_capstyle="round")
                if self.fill:
                    ax.fill_between(xs, ys, color=color, alpha=0.18, zorder=2,
                                    linewidth=0)
                if ctx.style.annotate:
                    sh.annotate_points(ax, xs, ys, themes.INK_SOFT)

        if cats is not None:
            ax.set_xticks(np.arange(len(cats)), sh.tick_labels(cats, ctx.channel("x")))


@register("area", "matplotlib")
class AreaRenderer(LineRenderer):
    fill = True

    def draw(self, ax, ctx: RenderContext) -> None:
        if ctx.style.stacked and ctx.has_color:
            self._stacked(ax, ctx)
        else:
            super().draw(ax, ctx)

    def _stacked(self, ax, ctx: RenderContext) -> None:
        categorical = self.x_is_categorical(ctx)
        # positions are shared by every facet; dates are not, and a band must not
        # run at zero through the ones only another facet has
        index = sh.categories(ctx.x_values() if categorical else ctx.pf, "x")
        if categorical:
            xs = np.arange(len(index))
        else:
            # a band has to run left to right, whatever `data.sort` ordered by
            index = sorted(index)
            xs = np.asarray(index)
        stack = sh.Stack(len(index))
        for cat, part in ctx.groups():
            ys = (part.set_index("x")["y"].reindex(index)
                      .fillna(0).to_numpy(dtype=float))
            base = stack.push(ys)
            ax.fill_between(xs, base, base + ys, color=ctx.color_for(cat), alpha=0.9,
                            label=str(cat), zorder=3, linewidth=0)
            if ctx.style.annotate:
                sh.annotate_segments(ax, xs, ys, base, False, themes.INK,
                                     themes.SURFACE)
        if categorical:
            ax.set_xticks(xs, sh.tick_labels(index, ctx.channel("x")))


def _left_to_right(part, cats):
    """Rows in the order the axis shows them, so the line never doubles back.

    On a categorical axis that is the categories' order, which `data.sort` may
    have changed, and not the order of their names.
    """
    if cats is None:
        return part.sort_values("x", kind="stable")
    return part.iloc[np.argsort(_xs(part, cats), kind="stable")]


def _by_style(part, styles):
    if not styles:
        yield 0, part
        return
    for i, s in enumerate(styles):
        sub = part[part["style"] == s]
        if len(sub):
            yield i, sub


def _label(cat, sub, styles):
    if cat is None and not styles:
        return None
    bits = [str(cat)] if cat is not None else []
    if styles:
        bits.append(str(sub["style"].iloc[0]))
    return " · ".join(bits)


def _xs(sub, cats):
    if cats is None:
        return sub["x"].to_numpy()
    return sub["x"].map(sh.positions(cats)).to_numpy(dtype=float)
