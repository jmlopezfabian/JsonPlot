"""Outputs other than a matplotlib figure.

    from jsonplot.export import to_vega_lite

    chart = to_vega_lite(spec, df)   # a dict: hand it to any Vega-Lite renderer
"""

from .vega import MAX_MARKS, SCHEMA_URL, to_vega_lite

__all__ = ["MAX_MARKS", "SCHEMA_URL", "to_vega_lite"]
