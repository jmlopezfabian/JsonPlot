"""Showing a chart to the model that wrote it, and letting it answer."""

import base64
import json
import subprocess
import sys

import matplotlib.pyplot as plt
import pytest

import jsonplot as jp
from jsonplot import _image, agent

BAR = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum"}
TITLED = {**BAR, "title": "Revenue by region"}
BROKEN = {**BAR, "x_axis": "regionn"}
#: Valid, but too big to preview.
HUGE = {**BAR, "title": "long title " * 500}


def no_fix(spec, errors):
    raise AssertionError("fix should not be called")


def title(figure) -> str:
    return " ".join(t.get_text() for t in [*figure.texts, *(a.title for a in figure.axes)])


# --------------------------------------------------------------------------
# preview
# --------------------------------------------------------------------------


@pytest.mark.parametrize("extra", [
    {}, {"figsize": [1000, 1000]}, {"figsize": [1000, 1]}, {"title": "long title " * 20}])
def test_the_image_is_bounded_and_no_figure_stays_open(df, extra):
    before = plt.get_fignums()
    shown = agent.preview({**BAR, **extra, "output": {"dpi": 600}}, df)
    assert shown.png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = shown.size
    assert max(width, height) <= _image.MAX_SIDE_PX + 2
    assert width * height <= _image.MAX_PIXELS * 1.01
    assert plt.get_fignums() == before


@pytest.mark.parametrize("fmt", ["figure", "png", "svg", "base64"])
def test_output_path_and_format_are_ignored(df, tmp_path, fmt):
    out = tmp_path / "chart.out"
    spec = {**BAR, "output": {"path": str(out), "format": fmt}}
    assert agent.preview(spec, df).png == agent.preview(BAR, df).png
    assert list(tmp_path.iterdir()) == []
    assert spec["output"] == {"path": str(out), "format": fmt}


def test_the_background_is_opaque(df):
    assert (agent.preview({**BAR, "output": {"transparent": True}}, df).png
            == agent.preview(BAR, df).png)


def test_the_blocks_of_each_api(df):
    shown = agent.preview(BAR, df)
    data = base64.b64encode(shown.png).decode()
    url = f"data:image/png;base64,{data}"
    assert shown.to_anthropic() == {"type": "image", "source": {
        "type": "base64", "media_type": "image/png", "data": data}}
    assert shown.to_openai() == {"type": "image_url", "image_url": {"url": url}}
    assert shown.to_openai(api="responses") == {"type": "input_image", "image_url": url}
    json.dumps([shown.to_anthropic(), shown.to_openai()])
    with pytest.raises(ValueError, match="responses"):
        shown.to_openai(api="completions")


def test_the_repr_does_not_carry_the_image(df):
    assert len(repr(agent.preview(BAR, df))) < 100


def test_a_contract_that_cannot_be_previewed(df):
    with pytest.raises(jp.SpecErrorGroup) as broken:
        agent.preview(BROKEN, df)
    assert broken.value.errors == jp.validate(BROKEN, df)
    before = plt.get_fignums()
    with pytest.raises(jp.SpecErrorGroup) as huge:
        agent.preview(HUGE, df)
    assert [e.code for e in huge.value.errors] == ["IMAGE_TOO_LARGE"]
    assert plt.get_fignums() == before


def test_the_agent_module_needs_no_extra():
    code = ("import sys\n"
            "for name in ('mcp', 'anthropic', 'openai'): sys.modules[name] = None\n"
            "import jsonplot.agent\n")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


# --------------------------------------------------------------------------
# repair with a review
# --------------------------------------------------------------------------


def test_without_a_review_nothing_changes(df, monkeypatch):
    monkeypatch.setattr(agent, "preview", None)  # calling it would fail
    res = agent.repair(BROKEN, df, lambda spec, errors: BAR)
    assert res.ok and res.spec == BAR and res.attempts == 2
    assert len(res.history) == 1 and res.reviews == []
    assert res.report() == "figure produced in 2 attempt(s)"


@pytest.mark.parametrize("answer", [
    lambda spec: None,
    lambda spec: spec,
    lambda spec: json.dumps(spec),
    lambda spec: {"viz_type": "bar", "encoding": {
        "x": "region", "y": {"field": "revenue", "aggregate": "sum"}}},
])
def test_a_review_that_accepts(df, answer):
    seen = []

    def review(spec, shown):
        seen.append((spec, shown))
        return answer(spec)

    res = agent.repair(BAR, df, no_fix, review=review, max_reviews=3)
    assert res.ok and res.spec is BAR
    assert [r.outcome for r in res.reviews] == ["accepted"]
    [(spec, shown)] = seen
    assert spec == BAR and shown.png == agent.preview(BAR, df).png
    assert plt.get_fignums() == [res.figure.number]


def test_a_review_that_corrects(df):
    res = agent.repair(BAR, df, no_fix, review=lambda spec, shown: TITLED)
    assert res.spec == TITLED and "Revenue by region" in title(res.figure)
    assert [r.outcome for r in res.reviews] == ["corrected"]
    assert res.attempts == 1 and res.history == []
    assert "corrected" in res.report()
    assert plt.get_fignums() == [res.figure.number]


def test_a_correction_made_in_place_is_a_correction(df):
    original = dict(BAR)

    def review(spec, shown):
        spec["title"] = "Revenue by region"
        return spec

    res = agent.repair(original, df, no_fix, review=review)
    assert [r.outcome for r in res.reviews] == ["corrected"]
    assert res.spec == TITLED and original == BAR


def test_an_invalid_correction_can_be_fixed(df):
    res = agent.repair(BAR, df, lambda spec, errors: {**spec, "x_axis": "region"},
                       review=lambda spec, shown: {**TITLED, "x_axis": "regionn"})
    assert res.spec == TITLED
    [step] = res.reviews
    assert step.outcome == "corrected"
    assert [e.code for e in step.history[0]] == ["COLUMN_NOT_FOUND"]
    assert res.attempts == 1 and res.history == []


@pytest.mark.parametrize("bad", [BROKEN, "not a contract", True])
def test_an_invalid_correction_keeps_the_last_valid_contract(df, bad):
    fixes, looks = [], []

    def fix(spec, errors):
        fixes.append(spec)
        return spec

    def review(spec, shown):
        looks.append(spec)
        return TITLED if len(looks) == 1 else bad

    res = agent.repair(BAR, df, fix, max_attempts=2, review=review, max_reviews=5)
    assert res.ok and res.spec == TITLED and "Revenue by region" in title(res.figure)
    assert [r.outcome for r in res.reviews] == ["corrected", "discarded"]
    assert res.reviews[-1].spec == bad and len(res.reviews[-1].history) == 3
    assert len(fixes) == 2 and len(looks) == 2


def test_a_correction_that_cannot_be_drawn_keeps_the_previous_one(df, monkeypatch):
    real = agent.plot

    def plot(spec, df):
        if spec == TITLED:
            raise RuntimeError("the renderer failed")
        return real(spec, df)

    monkeypatch.setattr(agent, "plot", plot)
    res = agent.repair(BAR, df, no_fix, review=lambda spec, shown: TITLED)
    assert res.ok and res.spec == BAR
    [step] = res.reviews
    assert step.outcome == "discarded" and "the renderer failed" in step.error


@pytest.mark.parametrize("limit", [0, 1, 3])
def test_reviews_are_bounded(df, limit):
    looks = []

    def review(spec, shown):
        looks.append(spec)
        return {**BAR, "title": f"take {len(looks)}"}

    res = agent.repair(BAR, df, no_fix, review=review, max_reviews=limit)
    assert len(looks) == limit
    assert [r.outcome for r in res.reviews] == ["corrected"] * limit
    assert res.spec == ({**BAR, "title": f"take {limit}"} if limit else BAR)
    assert plt.get_fignums() == [res.figure.number]


def test_a_chart_too_big_to_preview_is_still_drawn(df):
    def review(spec, shown):
        raise AssertionError("there is nothing to show")

    res = agent.repair(HUGE, df, no_fix, review=review)
    assert res.ok
    [step] = res.reviews
    assert step.outcome == "not_previewed" and "IMAGE_TOO_LARGE" in step.error


def test_a_contract_that_never_validates_is_not_reviewed(df):
    def review(spec, shown):
        raise AssertionError("there is nothing to show")

    res = agent.repair(BROKEN, df, lambda spec, errors: spec, review=review)
    assert not res.ok and res.reviews == [] and len(res.history) == 3


def test_only_the_final_chart_is_written(df, tmp_path):
    first, last = tmp_path / "first.png", tmp_path / "last.png"
    during = []

    def review(spec, shown):
        during.append(list(tmp_path.iterdir()))
        return {**BAR, "output": {"path": str(last)}}

    agent.repair({**BAR, "output": {"path": str(first)}}, df, no_fix, review=review)
    assert during == [[]]
    assert list(tmp_path.iterdir()) == [last]
