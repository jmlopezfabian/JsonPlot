"""Everything the demo does that is not drawing widgets.

The server is shared by every visitor, so two rules hold here: a contract never
chooses a file or an unbounded size, and an API key is only ever handed to the
provider's client, never stored, logged or put in a message.
"""

from __future__ import annotations

import csv
import io
import json
import threading
from dataclasses import dataclass, field

import anthropic
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import openai  # noqa: E402
import pandas as pd  # noqa: E402

import jsonplot as jp  # noqa: E402
from jsonplot import agent  # noqa: E402
from jsonplot.spec.parse import canonical_dict  # noqa: E402

MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 20_000
MAX_COLUMNS = 40
MAX_CELL = 200
MAX_CONTRACT = 10_000
MAX_QUESTION = 1_000

ANTHROPIC = "Anthropic"
ANTHROPIC_MODEL = "claude-haiku-5-5"
ANTHROPIC_URL = "https://api.anthropic.com"
GEMINI = "Gemini"
#: stable, and in Gemini's free tier
GEMINI_MODEL = "gemini-3.8-flash"
#: the only hosts the server will ever send an OpenAI-style request to
COMPATIBLE = {
    "OpenAI": "https://api.openai.com/v1",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "Groq": "https://api.groq.com/openai/v1",
    GEMINI: "https://generativelanguage.googleapis.com/v1beta/openai/",
}

#: pyplot is global state and every visitor runs on a thread of the same process
DRAWING = threading.Lock()


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


class BadUpload(Exception):
    """An upload that cannot be used, with a message for the visitor."""


def sample() -> pd.DataFrame:
    """Invented shop sales, the same on every run."""
    n = 2000
    rng = np.random.default_rng(7)
    dates = pd.date_range("2024-01-01", "2025-06-30", freq="D")
    df = pd.DataFrame({
        "date": rng.choice(dates, n),
        "region": rng.choice(["North", "South", "Central", "East"], n,
                             p=[0.35, 0.25, 0.2, 0.2]),
        "channel": rng.choice(["Store", "Online"], n, p=[0.6, 0.4]),
        "units": rng.integers(1, 40, n),
        "price": np.round(rng.gamma(4, 12, n), 2),
        "satisfaction": np.clip(rng.normal(4.1, 0.7, n), 1, 5).round(1),
    })
    df["revenue"] = (df["units"] * df["price"]).round(2)
    return df.sort_values("date").reset_index(drop=True)


def read_csv(data: bytes) -> pd.DataFrame:
    if len(data) > MAX_BYTES:
        raise BadUpload(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    if b"\x00" in data:
        raise BadUpload("This does not look like a text CSV. Export it as CSV (UTF-8).")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise BadUpload("The file is not UTF-8. Save it as CSV (UTF-8) and try again.") from None
    header = text.split("\n", 1)[0]
    delimiter = max(",;\t|", key=header.count)
    try:
        df = pd.read_csv(io.StringIO(text), sep=delimiter, nrows=MAX_ROWS + 1,
                         index_col=False)
    except pd.errors.EmptyDataError:
        raise BadUpload("The file is empty.") from None
    except (pd.errors.ParserError, csv.Error, ValueError):
        raise BadUpload("The CSV could not be read: check that every row has the same "
                        "number of fields and that quotes are closed.") from None
    if df.empty:
        raise BadUpload("The file has a header but no rows.")
    if len(df) > MAX_ROWS:
        raise BadUpload(f"The file has more than {MAX_ROWS:,} rows.")
    if len(df.columns) > MAX_COLUMNS:
        raise BadUpload(f"The file has more than {MAX_COLUMNS} columns.")
    df.columns = [str(c)[:MAX_CELL] for c in df.columns]
    for name in df.columns:
        column = df[name]
        if pd.api.types.is_numeric_dtype(column) or pd.api.types.is_bool_dtype(column):
            continue
        column = column.map(lambda v: v[:MAX_CELL] if isinstance(v, str) else v)
        values = column.dropna().astype(str)
        if len(values) and values.str.match(r"\d{4}-\d{2}-\d{2}").all():
            try:
                column = pd.to_datetime(column, format="ISO8601")
            except (ValueError, TypeError):
                pass  # an impossible date: leave the column as text
        df[name] = column
    return df


# --------------------------------------------------------------------------
# Prepared contracts
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Example:
    question: str
    contract: dict
    fixed: dict | None = None


SAMPLE_EXAMPLES = [
    Example("Which region sells the most?", {
        "viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum",
        "sort": "-y", "title": "Revenue by region", "annotate": True}),
    Example("How did revenue move month by month?", {
        "viz_type": "line", "x_axis": "date", "y_axis": "revenue", "agg": "sum",
        "time_unit": "month", "group_by": "channel", "title": "Monthly revenue by channel"}),
    Example("How are prices distributed?", {
        "viz_type": "hist", "x_axis": "price", "title": "Distribution of prices"}),
    Example("Is satisfaction different between channels?", {
        "viz_type": "box", "x_axis": "channel", "y_axis": "satisfaction",
        "title": "Satisfaction by channel"}),
    Example("A contract with mistakes in it", {
        "viz_type": "bar", "x_axis": "Region", "y_axis": "revenu", "agg": "total",
        "title": "Revenue by region"},
        fixed={"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum",
               "title": "Revenue by region"}),
]


def starters(df: pd.DataFrame) -> list[Example]:
    """Prepared contracts for a file nobody has seen: built from column types."""
    numbers = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])
               and not pd.api.types.is_bool_dtype(df[c])]
    groups = [c for c in df.columns if c not in numbers
              and not pd.api.types.is_datetime64_any_dtype(df[c])
              and 1 < df[c].nunique() <= 30]
    dates = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    found = []
    if groups:
        found.append(Example(f"Rows per {groups[0]}", {
            "viz_type": "bar", "x_axis": groups[0], "agg": "count", "sort": "-y"}))
    if groups and numbers:
        found.append(Example(f"Total {numbers[0]} per {groups[0]}", {
            "viz_type": "bar", "x_axis": groups[0], "y_axis": numbers[0], "agg": "sum",
            "sort": "-y"}))
    if dates and numbers:
        found.append(Example(f"{numbers[0]} over time", {
            "viz_type": "line", "x_axis": dates[0], "y_axis": numbers[0], "agg": "sum",
            "time_unit": "month"}))
    if numbers:
        found.append(Example(f"Distribution of {numbers[0]}",
                             {"viz_type": "hist", "x_axis": numbers[0]}))
    # only offer what draws on this file
    return [e for e in found if not jp.validate(e.contract, df)]


def pretty(contract) -> str:
    return json.dumps(contract, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------


def prepare(text: str, dark: bool = False):
    """The contract as the server is willing to run it.

    `output` is removed, whatever spelling it came in, because it can name a
    file to write; the figure size is bounded; a dark page gets a dark chart
    unless the contract chose a theme. Text that is not an object is returned
    as it is, for `validate` to report.
    """
    canonical = canonical_dict(text)
    if canonical is None:
        return text
    canonical.pop("output", None)
    style = canonical.setdefault("style", {})
    if isinstance(style, dict):
        if dark:
            style.setdefault("theme", "dark")
        size = style.get("figsize")
        if isinstance(size, (list, tuple)) and len(size) == 2:
            try:
                style["figsize"] = [min(max(float(size[0]), 3), 16),
                                    min(max(float(size[1]), 2), 12)]
            except (TypeError, ValueError):
                pass  # not numbers: validation says so
    return canonical


@dataclass
class Drawing:
    png: bytes | None = None
    errors: list[dict] = field(default_factory=list)
    failure: str = ""


def draw(text: str, df: pd.DataFrame, dark: bool = False) -> Drawing:
    if len(text) > MAX_CONTRACT:
        return Drawing(failure=f"The contract is longer than {MAX_CONTRACT:,} characters.")
    try:
        with DRAWING:
            spec = prepare(text, dark)
            errors = jp.validate(spec, df)
            if errors:
                return Drawing(errors=[e.to_dict() for e in errors])
            figure = jp.plot(spec, df)
            try:
                buffer = io.BytesIO()
                figure.savefig(buffer, format="png", dpi=144, bbox_inches="tight",
                               pad_inches=0.2)
            finally:
                plt.close(figure)
        return Drawing(png=buffer.getvalue())
    except jp.SpecErrorGroup as group:
        return Drawing(errors=[e.to_dict() for e in group.errors])
    except Exception:
        return Drawing(failure="This contract could not be drawn on this data.")


# --------------------------------------------------------------------------
# The model
# --------------------------------------------------------------------------


class ModelFailed(Exception):
    """A message that is safe to show: it never quotes the provider or the key."""


def system_prompt(df: pd.DataFrame) -> str:
    return (jp.contract(df)
            + "\nAnswer the request with one contract, as a JSON object and nothing else.")


def json_in(reply: str) -> str:
    """The object inside a reply that may wrap it in prose or a code fence."""
    start, end = reply.find("{"), reply.rfind("}")
    text = reply[start:end + 1] if 0 <= start < end else reply
    try:
        return pretty(json.loads(text))
    except (ValueError, RecursionError):
        return text


def complete(provider: str, key: str, model: str, system: str, messages: list[dict]) -> str:
    """One model call. `provider` is ANTHROPIC or a key of COMPATIBLE."""
    if provider == ANTHROPIC:
        client = anthropic.Anthropic(api_key=key, base_url=ANTHROPIC_URL,
                                     timeout=60, max_retries=1)
        reply = client.messages.create(model=model, max_tokens=8000, system=system,
                                       messages=messages)
        if reply.stop_reason == "refusal":
            raise ModelFailed("The model declined to answer this request.")
        text = "".join(b.text for b in reply.content if b.type == "text")
    else:
        client = openai.OpenAI(api_key=key, base_url=COMPATIBLE[provider],
                               timeout=60, max_retries=1)
        reply = client.chat.completions.create(
            model=model, messages=[{"role": "system", "content": system}, *messages])
        text = reply.choices[0].message.content if reply.choices else ""
    if not text or not text.strip():
        raise ModelFailed("The model returned no text. Try again or use another model.")
    return text


def why(error: Exception) -> str:
    """A fixed sentence per kind of failure; the exception's own text is dropped."""
    status = getattr(error, "status_code", None)
    if isinstance(error, (anthropic.APIConnectionError, openai.APIConnectionError)):
        return "The provider could not be reached, or took too long. Try again."
    if status in (401, 403):
        return "The provider rejected the API key (or it has no access to this model)."
    if status == 404:
        return "The provider does not know that model ID."
    if status == 429:
        return "The provider says the key is out of quota or sending too fast."
    if status == 400:
        # Gemini answers 400, not 401, to a wrong key
        return "The provider rejected the request. Check the API key, model ID and credit."
    if isinstance(status, int):
        return f"The provider answered with an error (HTTP {status}). Try again."
    return "The model call failed. Check the provider, key and model, then try again."


@dataclass
class Answer:
    contract: str
    rounds: list[list[dict]]  # the errors of each contract that did not validate
    ok: bool


def ask(provider: str, key: str, model: str, question: str, df: pd.DataFrame,
        dark: bool = False) -> Answer:
    """A question in, a contract out, repaired by `jsonplot.agent.repair`."""
    system = system_prompt(df)
    messages = [{"role": "user", "content": question[:MAX_QUESTION]}]
    replies: list[str] = []

    def call() -> str:
        reply = complete(provider, key, model, system, messages)
        messages.append({"role": "assistant", "content": reply})
        replies.append(json_in(reply)[:MAX_CONTRACT])
        return replies[-1]

    def fix(_, errors: list[dict]):
        listed = json.dumps(errors, ensure_ascii=False)
        messages.append({"role": "user", "content":
                         f"That contract did not validate:\n{listed}\n"
                         "Answer with the corrected JSON object only."})
        DRAWING.release()  # other visitors must not wait for this network call
        try:
            reply = call()
        finally:
            DRAWING.acquire()
        return prepare(reply, dark)

    try:
        first = call()
        with DRAWING:
            result = agent.repair(prepare(first, dark), df, fix=fix, max_attempts=2)
            if result.figure is not None:
                plt.close(result.figure)
    except ModelFailed:
        raise
    except Exception as error:
        # `from None`: the original may quote the request, key included
        raise ModelFailed(why(error)) from None
    return Answer(replies[-1], [[e.to_dict() for e in r] for r in result.history], result.ok)
