"""The demo, run headless against the published jsonplot, with no network.

    uv venv /tmp/demo-venv
    uv pip install --python /tmp/demo-venv/bin/python -r demo/requirements.txt pytest
    /tmp/demo-venv/bin/python -m pytest demo -c /dev/null
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import anthropic
import openai
import pytest
from streamlit.testing.v1 import AppTest

import demo_core as core

APP = str(Path(__file__).with_name("app.py"))
SECRET = "sk-test-SECRET-1234567890"

GOOD = {"viz_type": "bar", "x_axis": "region", "y_axis": "units", "agg": "mean"}
BAD = {"viz_type": "bar", "x_axis": "region", "y_axis": "unitz", "agg": "mean"}


@pytest.fixture
def app():
    return AppTest.from_file(APP, default_timeout=60).run()


def images(at):
    return at.get("image")


def badges(at):
    return " ".join(m.value for m in at.markdown)


class Fake:
    """Stands in for both SDK clients and answers from a script."""

    def __init__(self, *replies):
        self.replies, self.calls, self.built = list(replies), [], []
        self.messages = SimpleNamespace(create=self._anthropic)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._openai))

    def __call__(self, **options):
        self.built.append(options)
        return self

    def _next(self, request):
        self.calls.append(json.loads(json.dumps(request)))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def _anthropic(self, **request):
        text = self._next(request)
        return SimpleNamespace(stop_reason="end_turn",
                               content=[SimpleNamespace(type="text", text=text)])

    def _openai(self, **request):
        message = SimpleNamespace(content=self._next(request))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def ask(at, question="Average units per region"):
    next(t for t in at.text_input if t.label == "API key").input(SECRET)
    next(t for t in at.text_input if t.label == "Or ask your own question").input(question)
    next(b for b in at.button if b.label == "Ask the model").click()
    return at.run()


def test_sample_data_draws_at_once(app):
    assert not app.exception
    assert len(images(app)) == 1
    assert "Prepared by hand, not model output" in badges(app)
    assert "region" in app.text_area[0].value


@pytest.mark.parametrize("example", core.SAMPLE_EXAMPLES, ids=lambda e: e.question)
def test_prepared_contracts(example):
    df = core.sample()
    drawn = core.draw(core.pretty(example.contract), df)
    if example.fixed:
        assert drawn.errors and any(e.get("hint") for e in drawn.errors)
        assert core.draw(core.pretty(example.fixed), df).png
    else:
        assert drawn.png, drawn.errors or drawn.failure


def test_failing_contract_shows_errors_and_the_correction(app):
    app.button_group[0].set_value("A contract with mistakes in it").run()
    assert not images(app)
    said = " ".join(e.value for e in app.error)
    assert "COLUMN" in said and "Hint" in said
    next(b for b in app.button if b.label == "Use the corrected contract").click().run()
    assert images(app) and not app.error
    assert "Prepared correction" in badges(app)


def test_editing_redraws(app):
    app.text_area[0].input('{"viz_type": "hist", "x_axis": "units"}').run()
    assert images(app) and "Edited by you" in badges(app)
    app.text_area[0].input("{not json").run()
    assert not images(app) and "INVALID" in app.error[0].value


def test_upload(app):
    app.radio[0].set_value("Upload a CSV").run()
    csv = b"city;day;sales\nLeon;2025-01-03;10\nPuebla;2025-02-04;20\nLeon;2025-03-05;5\n"
    app.file_uploader[0].upload("cities.csv", csv, "text/csv").run()
    assert not app.exception and not app.warning
    assert images(app) and "city" in app.text_area[0].value
    assert "3 rows, 3 columns" in app.expander[0].label


@pytest.mark.parametrize("data, said", [
    (b"", "empty"),
    (b"a,b\n", "no rows"),
    (b'a,b\n1,2\n3,4,5,6\n', "could not be read"),
    (b'a,b\n"1,2\n', "could not be read"),
    (b"\x89PNG\r\n\x00\x00", "not look like"),
    ("año,b\n1,2\n".encode("latin-1"), "UTF-8"),
    (b"a\n" + b"1\n" * (core.MAX_ROWS + 1), "rows"),
    (b",".join(b"c%d" % i for i in range(50)) + b"\n" + b",".join([b"1"] * 50), "columns"),
])
def test_bad_upload(app, data, said):
    app.radio[0].set_value("Upload a CSV").run()
    app.file_uploader[0].upload("bad.csv", data, "text/csv").run()
    assert not app.exception
    assert said in app.warning[0].value
    assert images(app), "the sample data is still drawn"


def test_size_cap():
    with pytest.raises(core.BadUpload, match="larger"):
        core.read_csv(b"a\n" + b"1" * core.MAX_BYTES)


def test_without_a_key_asking_says_what_to_do(app):
    next(b for b in app.button if b.label == "Ask the model").click().run()
    assert "API key" in app.info[0].value


def test_model_path_with_repair(app, monkeypatch):
    fake = Fake(f"Here it is:\n```json\n{json.dumps(BAD)}\n```", json.dumps(GOOD))
    monkeypatch.setattr(anthropic, "Anthropic", fake)
    ask(app)
    assert not app.exception and not app.error[1:]
    assert images(app)
    assert json.loads(app.text_area[0].value) == GOOD
    assert "Written by claude" in badges(app)
    assert any(e.label.startswith("Attempt 1") for e in app.expander)
    first, second = fake.calls
    assert first["model"] == "claude-haiku-5-5"
    assert "COLUMN_NOT_FOUND" in second["messages"][-1]["content"]
    assert fake.built[0]["base_url"] == core.ANTHROPIC_URL
    assert SECRET not in json.dumps(fake.calls)


def test_model_path_openai_compatible(app, monkeypatch):
    fake = Fake(json.dumps(GOOD))
    monkeypatch.setattr(openai, "OpenAI", fake)
    app.radio[1].set_value("OpenAI-compatible").run()
    next(t for t in app.text_input if t.label == "Model").input("some-model").run()
    ask(app)
    assert not app.exception and images(app)
    assert fake.built[0]["base_url"] == core.COMPATIBLE["OpenAI"]
    assert fake.calls[0]["messages"][0]["role"] == "system"


def test_model_path_gemini(app, monkeypatch):
    fake = Fake(json.dumps(GOOD))
    monkeypatch.setattr(openai, "OpenAI", fake)
    app.radio[1].set_value(core.GEMINI).run()
    assert "improve its products" in " ".join(c.value for c in app.caption)
    ask(app)
    assert not app.exception and images(app)
    assert fake.built[0]["base_url"].startswith("https://generativelanguage.googleapis.com/")
    assert fake.calls[0]["model"] == core.GEMINI_MODEL


def test_a_wrong_gemini_key_is_named_as_a_possible_cause():
    assert "API key" in core.why(SimpleNamespace(status_code=400))


def test_a_key_does_not_follow_to_another_provider(app):
    next(t for t in app.text_input if t.label == "API key").input(SECRET).run()
    app.radio[1].set_value("OpenAI-compatible").run()
    assert next(t for t in app.text_input if t.label == "API key").value == ""


def test_provider_errors_never_show_the_key(app, monkeypatch, caplog):
    monkeypatch.setattr(anthropic, "Anthropic",
                        Fake(RuntimeError(f"401 bad key {SECRET}")))
    ask(app)
    assert not app.exception
    assert "model call failed" in app.error[0].value
    assert SECRET not in " ".join(e.value for e in app.error)
    assert SECRET not in caplog.text


def test_a_model_that_never_gets_it_right(app, monkeypatch):
    fake = Fake(*[json.dumps(BAD)] * 3)
    monkeypatch.setattr(anthropic, "Anthropic", fake)
    ask(app)
    assert len(fake.calls) == 3
    assert not images(app) and app.error
    assert not core.DRAWING.locked()


def test_the_lock_is_released_when_a_repair_call_fails(app, monkeypatch):
    monkeypatch.setattr(anthropic, "Anthropic", Fake(json.dumps(BAD), RuntimeError("down")))
    ask(app)
    assert not core.DRAWING.locked()
    assert images(app), "the previous chart is still there"


@pytest.mark.parametrize("extra", [
    {"output": {"path": "stolen.png", "format": "png"}},
    {"path": "stolen.png"},
    {"format": "base64", "output": {"path": "stolen.png"}},
])
def test_a_contract_cannot_write_files(tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    drawn = core.draw(json.dumps({**GOOD, **extra}), core.sample())
    assert drawn.png, drawn.errors or drawn.failure
    assert not list(tmp_path.iterdir())


def test_figure_size_is_bounded():
    spec = core.prepare(json.dumps({**GOOD, "figsize": [900, 900]}))
    assert spec["style"]["figsize"] == [16, 12]
    assert core.prepare(json.dumps(GOOD), dark=True)["style"]["theme"] == "dark"
