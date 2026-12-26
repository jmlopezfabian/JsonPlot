"""A JSON contract and a DataFrame make a whole dashboard page.

This package is the pure half: parsing, validation, filtering, KPI and table
computation, the JSON Schema and the agent briefing. It does not import
Streamlit; the page is drawn by `jsonplot.dashboard.streamlit`.

    from jsonplot.dashboard import validate_dashboard
    from jsonplot.dashboard.streamlit import st_dashboard
"""

from .briefing import dashboard_contract, dashboard_schema
from .data import compute_kpi, compute_table, format_value
from .models import Control, Dashboard, Item, Kpi, Table
from .parse import parse_dashboard
from .validate import apply_controls, resolve_dashboard, validate_dashboard

__all__ = [
    "Control", "Dashboard", "Item", "Kpi", "Table", "apply_controls",
    "compute_kpi", "compute_table", "dashboard_contract", "dashboard_schema",
    "format_value", "parse_dashboard", "resolve_dashboard", "validate_dashboard",
]
