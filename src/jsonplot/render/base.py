"""The interface that crosses the core's boundary.

A renderer receives the plot frame — columns already named by role — and a set
of axes. It never sees the original DataFrame, the raw contract, or the
filters: all of that was resolved earlier. That is why a new backend does not
force a single change to the core.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace

import pandas as pd

from ..binding.binder import BoundChannel, BoundSpec
from ..theme import palettes


def palette_of(bound: BoundSpec) -> str:
    """`color.scheme` overrides `style.palette` when it names a palette."""
    color = bound.spec.encoding.color
    scheme = color.scheme if color is not None else None
    return scheme if scheme in palettes.PALETTES else bound.style.palette


@dataclass
class RenderContext:
    """Everything a renderer needs to know, already resolved."""

    bound: BoundSpec
    pf: pd.DataFrame
    mode: str = "light"
    series: list = field(default_factory=list)
    colors: dict = field(default_factory=dict)
    #: the whole frame, facets included: what shared axes and scales come from
    full: pd.DataFrame | None = None
    #: legend entry for the single unnamed series, when layers share the chart
    label: str | None = None
    #: (offset, width) of the base chart's bars when a layer's bars sit beside
    bar_slot: tuple[float, float] | None = None

    @classmethod
    def build(cls, bound: BoundSpec, pf: pd.DataFrame, mode: str) -> RenderContext:
        series, colors = [], {}
        color_ch = bound.get("color")
        # a quantitative color is resolved by the renderer with a continuous
        # ramp; only categorical slots are handed out here
        if ("color" in pf.columns and color_ch is not None
                and color_ch.type != "quantitative"):
            # order of appearance in the plot frame: color follows the entity,
            # not its rank within this particular chart
            series = list(pd.Index(pf["color"].drop_duplicates()))
            hexes = palettes.series_colors(palette_of(bound), len(series), mode)
            colors = dict(zip(series, hexes))
        return cls(bound=bound, pf=pf, mode=mode, series=series, colors=colors,
                   full=pf)

    def subset(self, pf: pd.DataFrame) -> RenderContext:
        """The same context over a different slice of data (one facet).

        Keeps `colors` so a category holds the same color across every facet,
        even one it does not appear in.
        """
        return replace(self, pf=pf)

    def x_values(self) -> pd.DataFrame:
        """The rows the x axis is laid out from: with a shared x, every facet's,
        so a position means the same category in all of them."""
        facet = self.bound.spec.encoding.facet
        shared = facet is not None and facet.share_x
        return self.full if shared and self.full is not None else self.pf

    # -- convenience accessors ---------------------------------------------

    @property
    def has_color(self) -> bool:
        return bool(self.series)

    @property
    def style(self):
        return self.bound.style

    def channel(self, role: str) -> BoundChannel | None:
        return self.bound.get(role)

    def color_for(self, category) -> str:
        return self.colors.get(category, self.base_color())

    def base_color(self) -> str:
        return palettes.get(palette_of(self.bound)).colors(self.mode)[0]

    def groups(self):
        """(category, sub-frame) per color series; a single one if no color."""
        if not self.has_color:
            yield None, self.pf
            return
        for cat in self.series:
            part = self.pf[self.pf["color"] == cat]
            if len(part):
                yield cat, part


class Renderer(ABC):
    """Draws one chart type onto a set of axes."""

    viz_type: str = ""
    backend: str = ""

    @abstractmethod
    def draw(self, ax, ctx: RenderContext) -> None:
        """Paint the marks. Titles, legend and grid are not its business: the
        driver handles those, identically for every type."""

    def finish(self, fig, axes, ctx: RenderContext) -> None:
        """Called once, after the layout is settled: for something that belongs
        to the whole figure, such as a color bar shared by the facets."""

    def x_is_categorical(self, ctx: RenderContext) -> bool:
        ch = ctx.channel("x")
        return bool(ch and ch.is_discrete)
