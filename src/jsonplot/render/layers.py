"""`layers`: further measures drawn over the base chart, sharing its x.

The base renderer draws first and unchanged; this adds the layers on the same
axes, or on a second y axis to the right.
"""

from __future__ import annotations

import matplotlib
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from ..theme import palettes
from .base import RenderContext, palette_of
from .mpl import _shared as sh

#: Marks that another series' bars must not cover.
THIN = ("line", "scatter")


def labels(bound) -> list[str]:
    """The legend entry of the base chart and of each layer, all distinct."""
    right = any(layer.axis == "right" for layer in bound.layers)
    out: list[str] = []
    entries = [(bound.get("y"), "left")] + [(la.y, la.axis) for la in bound.layers]
    for channel, axis in entries:
        text = f"{channel.title} ({axis})" if right else channel.title
        while text in out:
            text += " ·"
        out.append(text)
    return out


def bar_slots(bound) -> tuple[tuple[float, float] | None, dict[int, tuple[float, float]]]:
    """(offset, width) for the base bars and for each layer of bars, side by
    side so none hides another."""
    with_bars = [i for i, layer in enumerate(bound.layers) if layer.viz_type == "bar"]
    base_is_bar = bound.viz_type == "bar"
    slots = sh.bar_slots(len(with_bars) + base_is_bar) if with_bars or base_is_bar else []
    base = slots[0] if base_is_bar else None
    return base, dict(zip(with_bars, slots[base_is_bar:]))


def draw(ax, ctx: RenderContext, frames: list[pd.DataFrame]):
    """Draw every layer. Returns the right-hand axes, or None."""
    bound = ctx.bound
    x = bound.get("x")
    positional = bound.viz_type == "bar" or x.is_discrete
    cats = sh.categories(ctx.pf, "x")
    at = sh.positions(cats)
    temporal = x.type == "temporal"

    def place(values: pd.Series) -> np.ndarray:
        if positional:
            return np.array([at[v] for v in values], dtype=float)
        if temporal:
            return mdates.date2num(values)
        return values.to_numpy(dtype=float)

    unit = 1.0
    if not positional:  # bars on a continuous axis are as wide as its spacing
        gaps = np.diff(np.unique(place(ctx.pf["x"])))
        unit = float(gaps.min()) if len(gaps) else 1.0

    right = None
    if any(layer.axis == "right" for layer in bound.layers):
        right = ax.twinx()
        right.spines["right"].set_visible(True)
        right.grid(False)

    names = labels(bound)
    ink = matplotlib.rcParams["axes.labelcolor"]  # legible on either theme
    colors = palettes.series_colors(palette_of(bound), len(bound.layers) + 1, ctx.mode)
    _, slots = bar_slots(bound)
    for i, (layer, pf) in enumerate(zip(bound.layers, frames)):
        target = right if layer.axis == "right" else ax
        xs, ys = place(pf["x"]), pf["y"].to_numpy(dtype=float)
        color, label = colors[i + 1], names[i + 1]
        if layer.viz_type == "bar":
            offset, width = slots[i]
            target.bar(xs + offset * unit, ys, width=width * unit, color=color,
                       label=label, zorder=3)
            if ctx.style.annotate:
                sh.annotate_bars(target, xs + offset * unit, ys, False, ink)
            continue
        if layer.viz_type == "scatter":
            target.scatter(xs, ys, color=color, label=label, s=48, zorder=4,
                           edgecolors=ax.get_facecolor(), linewidths=0.8)
        else:
            order = np.argsort(xs, kind="stable")
            target.plot(xs[order], ys[order], color=color, label=label, zorder=3.2,
                        marker="o" if len(xs) == 1 else None,
                        solid_capstyle="round")
            if layer.viz_type == "area":
                target.fill_between(xs[order], ys[order], color=color, alpha=0.18,
                                    zorder=2, linewidth=0)
        if ctx.style.annotate:
            sh.annotate_points(target, xs, ys, ink)

    if right is not None:
        _stacking_order(ax, right, bound)
        titles = dict.fromkeys(la.y.title for la in bound.layers if la.axis == "right")
        right.set_ylabel(", ".join(titles))
    return right


def grid_behind(ax, right, grid: str) -> None:
    """With the left side raised, its gridlines would cross the right side's
    bars. Redraw them on the right axes, underneath, at the same places."""
    if grid == "none" or ax.get_zorder() <= right.get_zorder():
        return
    ink = {"color": matplotlib.rcParams["grid.color"],
           "linewidth": matplotlib.rcParams["grid.linewidth"]}
    to_axes = ax.transData + ax.transAxes.inverted()
    wanted = [("x", ax.get_xticks()), ("y", ax.get_yticks())]
    for axis, ticks in wanted:
        if grid not in (axis, "both"):
            continue
        for tick in ticks:
            point = (tick, ax.get_ylim()[0]) if axis == "x" else (ax.get_xlim()[0], tick)
            at = to_axes.transform(point)[0 if axis == "x" else 1]
            if 0 <= at <= 1:
                ends = ([0, 1], [at, at]) if axis == "y" else ([at, at], [0, 1])
                right.plot(*ends, transform=right.transAxes, zorder=0.5,
                           label="_grid", scalex=False, scaley=False, **ink)
    ax.grid(False)


def _stacking_order(ax, right, bound) -> None:
    """The right axes paint over the left ones. When that would put its bars on
    top of the left side's lines, raise the left side instead."""
    on_right = [la.viz_type for la in bound.layers if la.axis == "right"]
    on_left = [bound.viz_type] + [la.viz_type for la in bound.layers if la.axis == "left"]
    if not set(on_right) & set(THIN) and set(on_left) & set(THIN):
        ax.set_zorder(right.get_zorder() + 1)
        ax.patch.set_visible(False)
