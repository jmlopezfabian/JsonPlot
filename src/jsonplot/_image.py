"""The chart as a PNG of bounded size: what a model is shown.

Shared by `jsonplot.agent` and `jsonplot.mcp`, so it depends on neither, nor on
any optional extra. It never writes a file, whatever the contract says.
"""

from __future__ import annotations

import io
import math
import struct

import matplotlib
import pandas as pd

from . import api
from .binding.errors import SpecError, SpecErrorGroup
from .render.driver import close, render
from .spec.models import Spec
from .transform.pipeline import build_plot_frame

#: Limits of one rendered image.
MAX_SIDE_PX = 2000
MAX_PIXELS = 4_000_000
MAX_FIGSIZE_IN = 30.0
MIN_FIGSIZE_IN = 1.0
#: Below this, text cannot be rasterized; a figure that needs less is refused.
MIN_DPI = 10


def _clamp_dpi(dpi: float, width: float, height: float) -> float:
    return min(dpi, MAX_SIDE_PX / max(width, height),
               math.sqrt(MAX_PIXELS / (width * height)))


def _inches(value: float, default: float) -> float:
    if not math.isfinite(value):
        return default
    return min(max(value, MIN_FIGSIZE_IN), MAX_FIGSIZE_IN)


def bounded_png(spec: Spec, df: pd.DataFrame) -> bytes:
    """Draw a parsed contract into PNG bytes no larger than the pixel limits.

    The limit is applied twice: to the figure asked for, before anything is
    allocated, and to the figure drawn, which facets and outside legends make
    bigger than `figsize`. Raises `SpecErrorGroup` when the contract cannot be
    executed or the drawn figure cannot be made to fit.
    """
    w, h = spec.style.figsize
    w, h = _inches(w, 10.0), _inches(h, 6.0)
    dpi = max(1, int(_clamp_dpi(spec.output.dpi, w, h)))
    spec = spec.model_copy(update={
        "style": spec.style.model_copy(update={"figsize": (w, h)}),
        "output": spec.output.model_copy(update={"dpi": dpi, "path": None}),
    })
    bound = api.resolve(spec, df)
    # titles and labels come from a model: never hand them to a LaTeX process
    with matplotlib.rc_context({"text.usetex": False}):
        fig = render(bound, build_plot_frame(bound))
        try:
            box = fig.get_tightbbox()  # inches; bbox_inches="tight" adds a margin
            dpi = _clamp_dpi(dpi, box.width + 0.25, box.height + 0.25)
            if dpi < MIN_DPI:
                raise SpecErrorGroup([SpecError(
                    "IMAGE_TOO_LARGE", "style",
                    "the drawn figure does not fit in the pixel limit",
                    hint="shorten titles and labels, or use fewer facets or more "
                         "facet columns")])
            fig.set_dpi(dpi)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                        transparent=spec.output.transparent)
            return buf.getvalue()
        finally:
            close(fig)


def png_size(data: bytes) -> tuple[int, int]:
    """(width, height) in pixels, read from the PNG header."""
    width, height = struct.unpack(">II", data[16:24])
    return width, height
