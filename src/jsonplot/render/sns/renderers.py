"""seaborn backend.

It gets exactly the same plot frame as the matplotlib backend — columns "x",
"y", "color" — so these renderers are thin by construction: all the data logic
already happened before the boundary. If one of them needed to filter or
aggregate something, the abstraction would be in the wrong place.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import seaborn as sns

from ...theme import themes
from ..base import RenderContext, Renderer
from ..registry import register
from ..mpl import _shared as sh
from ..mpl.distribution import hist_edges
from ..mpl.heatmap import HeatmapRenderer
from ..mpl.scatter import ScatterRenderer


class _SnsRenderer(Renderer):
    def common(self, ctx: RenderContext) -> dict:
        # seaborn's legend is left on: it labels the artists, and the driver
        # removes the box to draw its own
        kw: dict = {"data": ctx.pf}
        if ctx.has_color:
            kw["hue"] = "color"
            kw["hue_order"] = ctx.series
            kw["palette"] = ctx.colors
        else:
            kw["color"] = ctx.base_color()
        return kw


@register("bar", "seaborn")
class SnsBar(_SnsRenderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        horizontal = ctx.style.orientation == "horizontal"
        axes = {"y": "x", "x": "y"} if horizontal else {"x": "x", "y": "y"}
        # saturation=1: the palette colors are already validated, seaborn must
        # not desaturate them on its own
        sns.barplot(ax=ax, errorbar=None, saturation=1, **axes,
                    order=sh.categories(ctx.x_values(), "x"), **self.common(ctx))
        if ctx.style.annotate:
            for bars in ax.containers:
                ax.bar_label(bars, labels=[sh.fmt_number(v) for v in bars.datavalues],
                             padding=3, fontsize=9, color=themes.INK_SOFT)
        _relabel(ax, ctx, horizontal)


@register("line", "seaborn")
class SnsLine(_SnsRenderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        kw = self.common(ctx)
        if "style" in ctx.pf.columns:
            kw.update(style="style", style_order=sh.categories(ctx.full, "style"))
        sns.lineplot(ax=ax, x="x", y="y", errorbar=None, **kw)
        if ctx.style.annotate:
            sh.annotate_points(ax, ctx.pf["x"], ctx.pf["y"], themes.INK_SOFT)


@register("scatter", "seaborn")
class SnsScatter(_SnsRenderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        color = ctx.channel("color")
        if color is not None and color.type == "quantitative":
            # seaborn would need hue for it and has no colorbar; same marks
            ScatterRenderer().draw(ax, ctx)
            return
        kw = self.common(ctx)
        if "style" in ctx.pf.columns:
            kw.update(style="style", style_order=sh.categories(ctx.full, "style"))
        if "size" in ctx.pf.columns:
            kw["size"] = "size"
            kw["sizes"] = tuple(ctx.bound.spec.encoding.size.range)
            kw["size_norm"] = (ctx.full["size"].min(), ctx.full["size"].max())
        sns.scatterplot(ax=ax, x="x", y="y", **kw)


@register("hist", "seaborn")
class SnsHist(_SnsRenderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        edges = hist_edges(ctx)
        kw = self.common(ctx)
        sns.histplot(ax=ax, x="x", bins=list(edges), multiple="stack", **kw)
        # histplot labels no artist, so the driver would find no series to list
        for category, color in ctx.colors.items():
            ax.bar([], [], color=color, label=str(category))
        if ctx.channel("x").type == "temporal":
            ax.set_xlim(mdates.num2date(edges[0]), mdates.num2date(edges[-1]))


@register("heatmap", "seaborn")
class SnsHeatmap(HeatmapRenderer):
    """The matplotlib grid as it is: seaborn would draw the same cells, and its
    own color bar per axes is one too many for facets."""


@register("box", "seaborn")
class SnsBox(_SnsRenderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        _categorical(sns.boxplot, ax, ctx, fliersize=3)


@register("violin", "seaborn")
class SnsViolin(_SnsRenderer):
    def draw(self, ax, ctx: RenderContext) -> None:
        _categorical(sns.violinplot, ax, ctx, cut=0, inner="quartile")


def _categorical(fn, ax, ctx: RenderContext, **extra) -> None:
    horizontal = ctx.style.orientation == "horizontal"
    kw = {"data": ctx.pf}
    if ctx.has_color:
        kw.update(hue="color", hue_order=ctx.series, palette=ctx.colors)
    else:
        kw["color"] = ctx.base_color()
    if "x" not in ctx.pf.columns:
        axes = {"x": "y"} if horizontal else {"y": "y"}
    else:
        axes = {"x": "y", "y": "x"} if horizontal else {"x": "x", "y": "y"}
        kw["order"] = sh.categories(ctx.x_values(), "x")
    fn(ax=ax, **axes, **kw, **extra)
    _relabel(ax, ctx, horizontal)


def _relabel(ax, ctx: RenderContext, horizontal: bool) -> None:
    """Readable labels on the discrete axis; the driver sets the axis titles."""
    axis = ax.yaxis if horizontal else ax.xaxis
    ch = ctx.channel("x")
    if ch is None or ch.type != "temporal":
        return
    cats = sh.categories(ctx.x_values(), "x")
    axis.set_ticks(range(len(cats)), sh.tick_labels(cats, ch))
