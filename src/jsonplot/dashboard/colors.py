"""Keep a series' colour when a control removes its neighbours.

The renderers hand out palette slots by order of appearance, so filtering out
the first region would repaint all the others. There is no contract option for
"this series takes that colour", so for the duration of one draw this registers
a palette holding the same hues, reordered so that each surviving series lands
on the slot it had on the unfiltered data.
"""

from __future__ import annotations

import contextlib
import hashlib
import threading
from typing import Any, Iterator

import pandas as pd

from ..api import resolve
from ..binding.errors import SpecErrorGroup
from ..render.base import palette_of
from ..theme import palettes
from ..transform.pipeline import build_plot_frame

_LOCK = threading.Lock()
_USERS: dict[str, int] = {}


def _series(spec: Any, df: pd.DataFrame) -> tuple[Any, list[str]]:
    """The bound spec and its colour series, in the order they are painted."""
    bound = resolve(spec, df)
    channel = bound.get("color")
    if channel is None or channel.type == "quantitative":
        return bound, []
    pf = build_plot_frame(bound)
    return bound, [str(v) for v in pf["color"].drop_duplicates()]


@contextlib.contextmanager
def stable_colors(spec: Any, full: pd.DataFrame, filtered: pd.DataFrame) -> Iterator[Any]:
    """The contract to draw `filtered` with: `spec` itself, or a copy pointing
    at a temporary palette when the slots would otherwise shift."""
    try:
        if len(filtered) == len(full):
            raise _Unchanged
        bound, universe = _series(spec, full)
        _, shown = _series(spec, filtered)
    except (SpecErrorGroup, _Unchanged):
        # a contract that cannot be drawn is reported by the draw itself
        yield spec
        return

    name = palette_of(bound)
    base = palettes.get(name)
    slots = list(range(len(base)))
    taken = {s: universe.index(s) for s in shown
             if s in universe and universe.index(s) < len(base)}
    free = [i for i in slots if i not in taken.values()]
    order = [taken[s] if s in taken else free.pop(0) for s in shown[:len(base)]]
    order += [i for i in slots if i not in order]
    if order == slots:
        yield spec
        return

    light = tuple(base.light[i] for i in order)
    dark = tuple(base.dark[i] for i in order)
    temp = "_dashboard-" + hashlib.sha1("".join(light + dark).encode()).hexdigest()[:10]
    contract = bound.spec.model_copy(update={
        "style": bound.spec.style.model_copy(update={"palette": temp})})
    color = contract.encoding.color
    if color is not None and color.scheme in palettes.PALETTES:
        contract = contract.model_copy(update={"encoding": contract.encoding.model_copy(
            update={"color": color.model_copy(update={"scheme": None})})})

    with _LOCK:
        _USERS[temp] = _USERS.get(temp, 0) + 1
        palettes.PALETTES[temp] = palettes.Palette(temp, light, dark)
    try:
        yield contract
    finally:
        with _LOCK:
            _USERS[temp] -= 1
            if not _USERS[temp]:
                del _USERS[temp], palettes.PALETTES[temp]


class _Unchanged(Exception):
    pass
