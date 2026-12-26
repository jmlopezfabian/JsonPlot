"""A whole page from a JSON contract.

    uv run streamlit run examples/dashboard_app.py

The contract lives in `dashboard.json`; nothing in it is executed.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sample_data import sales  # noqa: E402

from jsonplot.dashboard.streamlit import st_dashboard  # noqa: E402

st.set_page_config(page_title="jsonplot dashboard", layout="wide")


@st.cache_data
def load():
    return sales()


st_dashboard((HERE / "dashboard.json").read_text(encoding="utf-8"), load(), key="sales",
             interactive=True)
