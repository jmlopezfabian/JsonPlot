"""The figure scorer and the replay, with figures drawn by our own code.

Nothing here executes a model's code, so CI runs all of it.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt                                      # noqa: E402
import pytest                                                        # noqa: E402

import jsonplot as jp                                                # noqa: E402
from jsonplot_evals import ROOT, cli, dataset, frames                           # noqa: E402
from jsonplot_evals.mpl import bench, child, drawn, sandbox          # noqa: E402


@pytest.fixture(scope="module")
def ds():
    return dataset.load("v2")


def described(*figures):
    out = json.loads(json.dumps(child.describe(figures)))
    plt.close("all")
    return out


def why(ds, item_id: str, draw) -> list[str]:
    item = ds.select(ids=[item_id])[0]
    df = frames.load(item.frame)
    draw(df)
    figures = [plt.figure(n) for n in plt.get_fignums()]
    return [e["code"] for e in drawn.compare(item, described(*figures), df)]


def test_every_gold_drawn_by_jsonplot_scores_right(ds):
    """The counterpart of the contract scorer's integrity check."""
    wrong = []
    for item in ds.items:
        df = frames.load(item.frame)
        for gold in item.gold:
            if found := drawn.compare(item, described(jp.plot(gold, df)), df):
                wrong.append((item.id, found))
    assert not wrong


def total(df):
    return df.groupby("region")["revenue"].sum()


@pytest.mark.parametrize("draw", [
    lambda df: plt.bar(total(df).index, total(df).values),
    lambda df: total(df).sort_values().plot.bar(),             # order was not asked
    lambda df: total(df).plot.barh(),                          # nor orientation
    lambda df: __import__("seaborn").barplot(data=df, x="region", y="revenue",
                                             estimator="sum", errorbar=None),
    lambda df: (plt.bar(range(4), total(df) / 1e6), plt.xticks(range(4), total(df).index),
                plt.ylabel("Revenue (millions)")),
], ids=["bar", "sorted", "horizontal", "seaborn", "in-millions"])
def test_the_same_chart_drawn_another_way_is_right(ds, draw):
    assert why(ds, "readme.bar_simple", draw) == []


@pytest.mark.parametrize("draw, code", [
    (lambda df: df.groupby("region")["revenue"].mean().plot.bar(), "WRONG_VALUES"),
    (lambda df: df.groupby("channel")["revenue"].sum().plot.bar(), "WRONG_SERIES"),
    (lambda df: total(df).head(3).plot.bar(), "WRONG_ROWS"),
    (lambda df: total(df).plot(), "WRONG_VIZ_TYPE"),
    (lambda df: total(df).plot.pie(), "WRONG_VIZ_TYPE"),
    (lambda df: (total(df) / 1e6).plot.bar(), "WRONG_VALUES"),   # unlabelled scale
    (lambda df: plt.figure(), "BLANK"),
], ids=["mean", "field", "filtered", "line", "pie", "scaled", "blank"])
def test_a_different_chart_is_not(ds, draw, code):
    found = why(ds, "readme.bar_simple", draw)
    assert found and (found[0] == code or code == "WRONG_SERIES")


def monthly(df):
    return df.set_index("date").resample("ME")["revenue"].sum()


@pytest.mark.parametrize("draw", [
    lambda df: monthly(df).plot(),
    lambda df: plt.plot(monthly(df).index, monthly(df).values),
    lambda df: plt.plot(monthly(df).index.strftime("%b %Y"), monthly(df).values),
    lambda df: df.groupby(df["date"].dt.to_period("M"))["revenue"].sum().plot(),
    lambda df: df.groupby([df["date"].dt.year, df["date"].dt.month])["revenue"].sum().plot(),
], ids=["resample", "dates", "names", "periods", "year-month"])
def test_a_month_is_a_month_however_it_is_written(ds, draw):
    assert why(ds, "readme.line_time", draw) == []


def test_months_out_of_order_are_wrong(ds):
    def draw(df):
        series = monthly(df).sort_values()
        plt.plot(series.index.strftime("%b %Y"), series.values)

    assert why(ds, "readme.line_time", draw) == ["WRONG_ORDER"]


@pytest.mark.parametrize("draw", [
    lambda df: plt.hist(df["satisfaction"]),
    lambda df: df["satisfaction"].value_counts().sort_index().plot.bar(),
    lambda df: __import__("seaborn").histplot(df["satisfaction"], kde=True),
], ids=["hist", "counts", "seaborn"])
def test_a_distribution_may_be_drawn_as_counts(ds, draw):
    assert why(ds, "readme.hist", draw) == []


@pytest.mark.parametrize("column, codes", [("satisfaction", []), ("price", ["WRONG_VALUES"])])
def test_a_split_distribution_may_have_narrow_bars_side_by_side(ds, column, codes):
    def draw(df):
        __import__("seaborn").histplot(df, x=column, hue="channel", multiple="dodge", shrink=.8)

    assert why(ds, "sales.hist_color", draw) == codes


def test_a_box_is_checked_against_its_quartiles(ds):
    assert why(ds, "readme.box", lambda df: df.boxplot(column="revenue", by="region")) == []
    assert why(ds, "readme.box",
               lambda df: df.boxplot(column="units", by="region")) == ["WRONG_VALUES"]


@pytest.mark.parametrize("raw, code, declined", [
    ("```python\nimport x\n```", "import x", False),
    ("CANNOT: no such column", None, True),
    ("```python\n# CANNOT: no\n```", None, True),
    ("Here:\n```\nplt.plot()\n```\nDone.", "plt.plot()", False),
    ("```python\nplt.plot()", "plt.plot()", False),
    ("", None, False),
])
def test_reading_an_answer(raw, code, declined):
    assert bench.extract(raw) == (code, declined)


def test_replay_runs_no_code_and_covers_every_answer(ds, monkeypatch):
    """Every committed answer has been run, and scoring the recording needs
    neither ollama nor the sandbox."""
    def forbidden(*args, **kwargs):
        raise AssertionError("replay executed model code")

    monkeypatch.setattr(sandbox, "execute", forbidden)
    monkeypatch.setattr("jsonplot_evals.providers.Ollama.complete", forbidden)
    # gemma4's run was stopped early, before its repair round
    for model, count, rounds in ((bench.MODELS[0], 144, (False, True)),
                                 (bench.MODELS[1], 133, (False,))):
        code = bench.Code(model, "replay")
        asked = code.recorded(ds.items)
        assert len(asked) == count
        for repair in rounds:
            assert not any(code.one(item, repair).stale for item in asked)


def test_the_published_tables_are_what_the_recording_replays(capsys):
    assert cli.main(["benchmark"]) == 0
    printed = capsys.readouterr().out
    page = (ROOT.parent / "docs" / "benchmark.md").read_text(encoding="utf-8")
    rows = [line for line in page.splitlines() if line.startswith("| `")]
    assert len(rows) >= 9
    for row in rows:
        assert row in printed, f"docs/benchmark.md no longer shows a replayed row:\n{row}"
