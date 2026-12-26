"""Defects found while other features were being built on top of the core."""

from __future__ import annotations

import pandas as pd
import pytest

import jsonplot as jp
from jsonplot import cli


def _line(df, **extra):
    fig = jp.plot({"viz_type": "line", "x_axis": "k", "y_axis": "v",
                   "agg": "sum", **extra}, df)
    return list(fig.axes[0].lines[0].get_xdata())


def test_a_sorted_categorical_line_runs_left_to_right():
    df = pd.DataFrame({"k": ["a", "b", "c"], "v": [1, 3, 2]})
    assert _line(df, sort="-y") == [0, 1, 2]


@pytest.mark.parametrize("viz", ["bar", "line", "area"])
def test_a_column_mixing_text_and_numbers_draws(viz):
    df = pd.DataFrame({"k": ["a", 1, "b", 2], "v": [1, 2, 3, 4]})
    spec = {"viz_type": viz, "x_axis": "k", "y_axis": "v", "agg": "sum"}
    assert jp.validate(spec, df) == []
    assert jp.plot(spec, df, output="png")


def test_dollars_are_text_and_log_ticks_are_still_math():
    df = pd.DataFrame({"k": ["$a$", "b"], "v": [10, 10_000]})
    title = "price ($) vs $\\frac ($)"
    fig = jp.plot({"viz_type": "bar", "title": title,
                   "encoding": {"x": "k", "y": {"field": "v", "scale": "log"}}}, df)
    fig.canvas.draw()
    assert not fig._suptitle.get_parse_math()
    assert not any(t.get_parse_math() for t in fig.axes[0].get_xticklabels())
    assert all(t.get_parse_math() for t in fig.axes[0].get_yticklabels())


def test_one_late_value_that_is_not_a_date_is_not_erased(tmp_path):
    path = tmp_path / "d.csv"
    path.write_text("d\n" + "2024-01-01\n" * 300 + "pending\n")
    assert cli._read_data(str(path))["d"].iloc[-1] == "pending"
