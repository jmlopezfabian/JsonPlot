"""A dashboard contract as a Streamlit page.

    from jsonplot.dashboard.streamlit import st_dashboard

    st_dashboard(spec, df)

Streamlit hosts it: this only reads the contract, places widgets and draws the
tiles with `jsonplot.streamlit`. The semantics are `st_plot`'s: it returns `[]`
or the errors, and never takes the page down unless asked to.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import re
from typing import Any, Literal

import pandas as pd

from ..binding.errors import Code, SpecError, SpecErrorGroup
from ..spec.parse import parse_spec
from ..streamlit import show_errors, st, st_plot
from . import data
from .colors import stable_colors
from .models import Control, Dashboard, Item
from .parse import load, prefixed
from .validate import item_frames, resolve_dashboard

__all__ = ["st_dashboard", "escape"]

ErrorMode = Literal["show", "raise", "silent"]

_EMPTY = "No data for this selection."
_CONTROLS_PER_ROW = 4
_ALL = "(all)"
#: `st.metric` reads markdown in its value from 1.53 on; before, it is plain text.
_METRIC_MARKDOWN = tuple(int(p) for p in st.__version__.split(".")[:2]) >= (1, 53)


def st_dashboard(
    spec: Any,
    df: pd.DataFrame,
    *,
    interactive: bool = False,
    key: str | None = None,
    target: Any | None = None,
    errors: ErrorMode = "show",
) -> list[SpecError]:
    """Draw the dashboard. Returns `[]`, or the errors.

    A contract that does not fit the data draws nothing but its errors. A chart
    that stops being drawable only for the current selection shows its errors in
    its own tile, and the rest of the page stands.

    `errors` is "show", "raise" or "silent", as in `st_plot`. `key` prefixes the
    widget keys; give one to each dashboard if you place several on a page
    (without it they are numbered in the order they are drawn). `target` is any
    Streamlit container. `interactive` is handed to `st_plot`.
    """
    target = st if target is None else target
    try:
        dashboard = resolve_dashboard(spec, df)
    except SpecErrorGroup as group:
        if errors == "raise":
            raise
        if errors == "show":
            show_errors(group.errors, target=target)
        return group.errors

    if dashboard.title:
        target.title(escape(dashboard.title))
    if dashboard.description:
        target.markdown(escape(dashboard.description))

    domains = [data.control_domain(c, df) for c in dashboard.controls]
    values = _controls(dashboard, domains, key or _auto_key(spec, dashboard), target)
    frames = item_frames(dashboard, df, domains, values)
    raw_items = load(spec)[0]["items"]

    found: list[SpecError] = []
    for row in _rows(dashboard):
        widths = [dashboard.items[i].width for i in row]
        spare = dashboard.columns - sum(widths)
        slots = (target.columns(widths + [spare] if spare else widths)
                 if dashboard.columns > 1 else [target])
        for slot, i in zip(slots, row):
            item = dashboard.items[i]
            if item.kind == "chart":
                found += _chart(slot, raw_items[i]["chart"], i, item, df, frames[i],
                                interactive, errors)
            else:
                _tile(slot, item, frames[i])
    return found


def escape(text: str) -> str:
    """`text` shown literally by a Streamlit element that reads markdown (and
    would otherwise typeset `$...$` as LaTeX)."""
    text = re.sub(r"([\\`*_\[\]~$:<>|])", r"\\\1", text)
    # and what only means something at the start of a line: headings, lists, rules
    text = re.sub(r"(?m)^(\s*)(#|[-+](?=\s|$)|-(?=-)|=)", r"\1\\\2", text)
    return re.sub(r"(?m)^(\s*\d+)([.)])(?=\s|$)", r"\1\\\2", text)


def _markdown(text: str) -> str:
    """Markdown from a `text` item: kept as markdown, except that `$` outside
    code is a dollar sign, not the start of a formula."""
    parts = re.split(r"(```.*?```|`[^`\n]*`)", text, flags=re.DOTALL)
    for i in range(0, len(parts), 2):
        parts[i] = re.sub(r"(?<!\\)\$", r"\\$", parts[i])
    return "".join(parts)


# --------------------------------------------------------------------------
# Controls
# --------------------------------------------------------------------------


def _auto_key(spec: Any, dashboard: Dashboard) -> str:
    """A prefix that is stable across reruns and unused so far in this one."""
    text = json.dumps(dashboard.model_dump(), sort_keys=True, default=str)
    base = "jpd-" + hashlib.sha1(text.encode()).hexdigest()[:8]
    if not dashboard.controls:
        return base
    used = _keys_this_run()
    n = 0
    while f"{base}-{n}:{dashboard.controls[0].field}" in used:
        n += 1
    return f"{base}-{n}"


def _keys_this_run() -> Any:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx(suppress_warning=True)
    except ImportError:  # pragma: no cover - moved in some versions
        return ()
    holder = getattr(ctx, "shared", ctx)
    return getattr(holder, "widget_user_keys_this_run", ())


def _controls(dashboard: Dashboard, domains: list, key: str, target: Any) -> dict:
    values: dict = {}
    for start in range(0, len(dashboard.controls), _CONTROLS_PER_ROW):
        chunk = range(start, min(start + _CONTROLS_PER_ROW, len(dashboard.controls)))
        slots = target.columns(min(len(dashboard.controls), _CONTROLS_PER_ROW))
        for slot, i in zip(slots, chunk):
            control = dashboard.controls[i]
            values[control.field] = _widget(slot, control, domains[i],
                                            f"{key}:{control.field}")
    return values


def _widget(slot: Any, control: Control, domain: data.Domain, key: str) -> Any:
    """One control. Its default is written to the session state while there is
    none, and never passed as an argument: older versions of Streamlit take a
    widget whose arguments change for a new one, and start it over. State the
    data no longer supports is dropped first."""
    label = escape(control.label or control.field)
    default, _ = data.normalize_value(control, domain, control.default, "default")
    fresh = key not in st.session_state

    if control.type == "multiselect":
        if not fresh:
            kept = [v for v in st.session_state[key]
                    if data.match_option(v, domain.options)[0]]
            if len(kept) != len(st.session_state[key]):
                st.session_state[key] = kept
        if fresh:
            st.session_state[key] = default
        return slot.multiselect(label, domain.options, key=key, placeholder="All")

    if control.type == "select":
        options = [None, *domain.options]
        if not fresh and st.session_state[key] is not None \
                and not data.match_option(st.session_state[key], domain.options)[0]:
            del st.session_state[key]
            fresh = True
        if fresh:
            st.session_state[key] = default
        # a state of None is drawn as the placeholder, not as the first option
        return slot.selectbox(label, options, key=key, placeholder=_ALL,
                              format_func=lambda v: _ALL if v is None else str(v))

    if control.type == "search":
        if fresh:
            st.session_state[key] = default
        return slot.text_input(label, key=key)

    if control.type == "date_range":
        return _date_range(slot, label, domain, default, key, fresh)

    return _slider(slot, label, domain, default, key, fresh)


def _follow(key: str, domain: data.Domain) -> None:
    """Carry a range across a change in the data. An end left at the limit means
    "no limit", so it moves with the data; an end the viewer chose stays."""
    memory = f"{key}:domain"
    before = st.session_state.get(memory)
    st.session_state[memory] = (domain.low, domain.high)
    state = st.session_state.get(key)
    if before is None or before == (domain.low, domain.high) or not state:
        return
    if len(state) == 2:
        # a float handle returned to the end can stop half a step short of it
        slack = ((before[1] - before[0]) / 2000 if isinstance(before[0], float)
                 else dt.timedelta(0) if isinstance(before[0], dt.date) else 0)
        state = (domain.low if state[0] <= before[0] + slack else state[0],
                 domain.high if state[1] >= before[1] - slack else state[1])
    # written back even when equal: new limits make it a new widget to
    # Streamlit, which would start over
    st.session_state[key] = state


def _date_range(slot, label, domain, default, key, fresh) -> tuple:
    _follow(key, domain)
    if not fresh:
        state = st.session_state[key]
        if (any(not domain.low <= d <= domain.high for d in state)
                or list(state) != sorted(state)):
            del st.session_state[key]
            fresh = True
    if fresh:
        st.session_state[key] = default or (domain.low, domain.high)
    picked = slot.date_input(label, key=key, min_value=domain.low,
                             max_value=domain.high)
    picked = (picked,) if isinstance(picked, dt.date) else tuple(picked)
    # halfway through picking, keep showing the last complete range
    memory = f"{key}:last"
    if len(picked) == 1:
        slot.caption("Pick an end date.")
        return st.session_state.get(memory, ())
    st.session_state[memory] = picked
    return picked


def _slider(slot, label, domain, default, key, fresh) -> tuple:
    low, high = domain.low, domain.high
    if low == high:  # st.slider refuses an empty span, and there is nothing to choose
        slot.caption(f"{label}: {low:g}")
        return (low, high)
    step = 1 if domain.integer else (high - low) / 1000
    _follow(key, domain)
    if not fresh:
        a, b = st.session_state[key]
        if not low <= a <= b <= high:
            del st.session_state[key]
            fresh = True
    cast = int if domain.integer else float
    if fresh:
        a, b = default
        if domain.integer:
            a, b = math.floor(a), math.ceil(b)
        st.session_state[key] = (cast(a), cast(b))
    a, b = slot.slider(label, min_value=low, max_value=high, step=step, key=key)
    # a handle returned to the end must count as the end despite float steps
    if a - low < step / 2:
        a = low
    if high - b < step / 2:
        b = high
    return (a, b)


# --------------------------------------------------------------------------
# Tiles
# --------------------------------------------------------------------------


def _rows(dashboard: Dashboard) -> list[list[int]]:
    rows: list[list[int]] = []
    used = dashboard.columns
    for i, item in enumerate(dashboard.items):
        if used + item.width > dashboard.columns:
            rows.append([])
            used = 0
        rows[-1].append(i)
        used += item.width
    return rows


def _tile(slot: Any, item: Item, frame: pd.DataFrame | None) -> None:
    if item.text is not None:
        slot.markdown(_markdown(item.text))
    elif item.kpi is not None:
        kpi = item.kpi
        # the frame already carries the KPI's filters
        value = data.compute_kpi(kpi.model_copy(update={"filters": []}), frame)
        label = kpi.label or (f"{kpi.agg}({kpi.field})" if kpi.field else kpi.agg)
        text = data.format_value(kpi, value)
        slot.metric(escape(label), escape(text) if _METRIC_MARKDOWN else text)
        if value is None:
            slot.caption(_EMPTY if frame.empty else "Not enough values to compute it.")
    else:
        table = item.table
        if table.title:
            slot.markdown(f"**{escape(table.title)}**")
        if frame.empty:
            slot.info(_EMPTY)
        else:
            slot.dataframe(data.compute_table(table, frame), hide_index=True)


def _chart(slot: Any, chart: dict, index: int, item: Item, full: pd.DataFrame,
           frame: pd.DataFrame, interactive: bool, mode: str) -> list[SpecError]:
    if frame.empty:
        _empty_chart(slot, chart)
        return []
    spec, _ = parse_spec(chart)
    transparent = (spec.output.transparent
                   if "transparent" in spec.output.model_fields_set else True)
    extra = {"interactive": interactive} if interactive else {}
    with stable_colors(chart, full, frame) as contract:
        errors = st_plot(contract, frame, target=slot, errors="silent",
                         transparent=transparent, **extra)
    if not errors:
        return []
    if all(e.code == Code.EMPTY_RESULT for e in errors):
        _empty_chart(slot, chart)
        return []
    errors = [prefixed(e, f"items[{index}].chart") for e in errors]
    if mode == "raise":
        raise SpecErrorGroup(errors)
    if mode == "show":
        show_errors(errors, target=slot)
    return errors


def _empty_chart(slot: Any, chart: dict) -> None:
    spec, _ = parse_spec(chart)
    title = spec.style.title if spec else None
    slot.info(f"**{escape(title)}** — {_EMPTY}" if title else _EMPTY)
