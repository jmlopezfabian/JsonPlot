"""What an agent needs in order to write contracts that work.

The repair loop lives outside the framework — whoever orchestrates the agent
decides how many retries to allow — but the framework has to make it possible:
validate without rendering, return structured errors, and show the model the
chart its contract drew. That is all this module is.
"""

from __future__ import annotations

import base64
import copy
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import pandas as pd

from ._image import bounded_png, png_size
from .api import describe_dataframe, plot, validate
from .binding.errors import SpecError, SpecErrorGroup
from .spec.briefing import SECTION_NAMES, contract
from .spec.parse import parse_spec
from .spec.schema import capability_summary, json_schema, tool_definition

__all__ = [
    "context", "contract", "columns", "json_schema", "tool_definition",
    "capability_summary", "SECTION_NAMES", "preview", "Preview", "repair",
    "RepairResult", "Review", "errors_as_json",
]

#: How many repair attempts are worth granting before degrading.
DEFAULT_ATTEMPTS = 2


def context(
    df: pd.DataFrame,
    examples: int = 3,
    sections: tuple[str, ...] | None = None,
) -> str:
    """Everything the model needs before it writes a contract: this data, and
    the contract itself.

    The contract half is generated from the live definitions (see
    `jsonplot.spec.briefing`), so it never describes a version of the framework
    that no longer exists. Narrow it with `sections` when the prompt budget is
    tight, but narrow it gently: `uv run evals ablation` puts dropping any one
    section inside the noise, and cutting down to `("types", "channels",
    "rules")` — with the columns kept — loses 51 of 144 requests. The document
    is redundant, not padded: no one part carries it, and most of it together
    does. The `df` is the exception. Its column list is 677 characters and 34
    requests, the only part this eval can show paying for itself.
    """
    doc = contract(df, include=sections, examples=examples)
    assert isinstance(doc, str)
    return doc


def columns(df: pd.DataFrame, examples: int = 3) -> str:
    """Just the column list.

    Naming the real columns eliminates most COLUMN_NOT_FOUND errors, which are
    by far the most common failure; when the contract is already in the system
    prompt, this is all a turn needs to add.
    """
    desc = describe_dataframe(df, examples)
    lines = [f"DataFrame: {desc['n_rows']} rows, {len(desc['columns'])} columns", ""]
    for name, info in desc["columns"].items():
        bits = [f"{name}: {info['dtype']} ({info['inferred_type']})",
                info.get("note") or f"{info['n_unique']} distinct values"]
        if "min" in info:
            bits.append(f"range {info['min']} – {info['max']}")
        if info.get("examples"):
            bits.append("e.g. " + ", ".join(_brief(repr(v)) for v in info["examples"]))
        if info["n_null"]:
            bits.append(f"{info['n_null']} nulls")
        lines.append("  - " + "; ".join(bits))
    return "\n".join(lines)


def _brief(text: str, limit: int = 200) -> str:
    """One long cell must not fill the prompt."""
    return text if len(text) <= limit else text[:limit] + "…"


@dataclass(frozen=True)
class Preview:
    """A drawn chart, ready to be shown to a model.

    The two `to_*` methods return plain dicts, one image block each, to put in
    the `content` list of a user message. Neither SDK is needed to build them.
    """

    #: The image itself. Left out of the repr: it is thousands of bytes.
    png: bytes = field(repr=False)

    @property
    def size(self) -> tuple[int, int]:
        """(width, height) in pixels."""
        return png_size(self.png)

    def to_anthropic(self) -> dict:
        """An image block for Anthropic's Messages API."""
        return {"type": "image",
                "source": {"type": "base64", "media_type": "image/png",
                           "data": self._base64()}}

    def to_openai(self, api: Literal["chat", "responses"] = "chat") -> dict:
        """An image block for one of OpenAI's two APIs, which spell it differently.

        `"chat"` is Chat Completions, also what most OpenAI-compatible servers
        speak: `{"type": "image_url", "image_url": {"url": ...}}`.
        `"responses"` is the Responses API:
        `{"type": "input_image", "image_url": ...}`. Each API rejects the
        other's block.
        """
        url = "data:image/png;base64," + self._base64()
        if api == "chat":
            return {"type": "image_url", "image_url": {"url": url}}
        if api == "responses":
            return {"type": "input_image", "image_url": url}
        raise ValueError(f"api must be 'chat' or 'responses', not {api!r}")

    def _base64(self) -> str:
        return base64.b64encode(self.png).decode("ascii")


def preview(spec: Any, df: pd.DataFrame) -> Preview:
    """Draw the chart for a model to look at.

    The image is at most 2000 px per side and 4 million pixels, whatever
    `figsize` and `dpi` ask for. The rest of `output` is ignored: no file is
    written, the result is a PNG whatever `output.format` says, and the
    background is opaque, because a model given a transparent one may see dark
    text on black. Raises `SpecErrorGroup` when the contract cannot be drawn, or
    when the figure cannot be made to fit (`IMAGE_TOO_LARGE`).
    """
    errors = validate(spec, df)
    if errors:
        raise SpecErrorGroup(errors)
    parsed, _ = parse_spec(spec)
    assert parsed is not None  # it validated
    opaque = parsed.output.model_copy(update={"transparent": False})
    return Preview(bounded_png(parsed.model_copy(update={"output": opaque}), df))


@dataclass
class Review:
    """One round of visual review inside `repair`.

    `outcome` is one of:

    * `"accepted"`: the reviewer kept the chart it was shown;
    * `"corrected"`: it returned another contract, which replaced the previous one;
    * `"discarded"`: it returned another contract that did not validate, even
      after `fix`, or that could not be drawn; the previous one was kept;
    * `"not_previewed"`: the chart could not be drawn as a preview, so the
      reviewer was not called.
    """

    outcome: Literal["accepted", "corrected", "discarded", "not_previewed"]
    #: The contract this round ended with; when discarded, the one thrown away.
    spec: Any
    #: The validation errors of the returned contract, one list per failed attempt.
    history: list[list[SpecError]] = field(default_factory=list)
    #: The exception that stopped a drawing, when one did.
    error: str | None = None


class RepairResult:
    """The outcome of a repair loop: what came out and what it cost.

    `attempts` and `history` are about the original contract. What the visual
    review did, when there was one, is in `reviews`.
    """

    def __init__(self, figure=None, spec=None, attempts=0, history=None, reviews=None):
        self.figure = figure
        self.spec = spec
        self.attempts = attempts
        self.history: list[list[SpecError]] = history or []
        self.reviews: list[Review] = reviews or []

    @property
    def ok(self) -> bool:
        return self.figure is not None

    def report(self) -> str:
        if self.ok:
            text = f"figure produced in {self.attempts} attempt(s)"
            if self.reviews:
                text += "; visual review: " + ", ".join(r.outcome for r in self.reviews)
            return text
        return ("could not produce a figure; last error:\n"
                + "\n".join(f"  · {e}" for e in (self.history[-1] if self.history else [])))


def repair(
    spec: Any,
    df: pd.DataFrame,
    fix: Callable[[Any, list[dict]], Any],
    max_attempts: int = DEFAULT_ATTEMPTS,
    review: Callable[[Any, Preview], Any] | None = None,
    max_reviews: int = 1,
) -> RepairResult:
    """Validate, and when it fails ask `fix` for a corrected contract. N times.

    `fix(spec, errors)` receives the contract that failed and the errors already
    serialized to dicts — ready to drop into a prompt — and returns the next
    contract. Returning the same one burns an attempt and ends the loop.

    With `review`, a contract that validates is also drawn and shown:
    `review(spec, preview)` receives a copy of the contract and its `Preview`.
    It accepts the chart by returning `None` or an equivalent contract, and
    anything else it returns is taken as a corrected contract. That one is
    validated like the first, with up to `max_attempts` calls to `fix`; if it
    still fails, or cannot be drawn, the last valid contract is kept and the
    review ends. At most `max_reviews` calls to `review` are made, so a
    correction from the last one is validated and drawn but not looked at again.

    Only the final contract is drawn as `figure`, so `output.path` is written
    once. Exceptions raised by `fix` and `review` are not caught.
    """
    current, valid, history = _until_valid(spec, df, fix, max_attempts)
    if not valid:
        return RepairResult(None, current, max_attempts + 1, history)
    attempts = len(history) + 1
    if review is None:
        return RepairResult(plot(current, df), current, attempts, history)

    reviews: list[Review] = []
    # every contract that validated, oldest first, with the round it came from
    kept: list[tuple[Any, Review | None]] = [(current, None)]
    for _ in range(max_reviews):
        try:
            shown = preview(current, df)
        except Exception as exc:
            # not fatal: the figure itself may still be drawable, and if it is
            # not, `plot` below says so
            reviews.append(Review("not_previewed", current, error=_describe(exc)))
            break
        # a copy, so that editing it in place is still seen as a change
        answer = review(copy.deepcopy(current), shown)
        if answer is None or _equivalent(answer, current):
            reviews.append(Review("accepted", current))
            break
        answer, valid, errors = _until_valid(answer, df, fix, max_attempts)
        step = Review("corrected" if valid else "discarded", answer, errors)
        reviews.append(step)
        if not valid:
            break
        current = answer
        kept.append((current, step))

    while True:
        current, origin = kept.pop()
        try:
            figure = plot(current, df)
        except Exception as exc:
            if origin is None:
                raise
            origin.outcome, origin.error = "discarded", _describe(exc)
        else:
            return RepairResult(figure, current, attempts, history, reviews)


def _until_valid(
    spec: Any, df: pd.DataFrame, fix: Callable[[Any, list[dict]], Any], max_attempts: int,
) -> tuple[Any, bool, list[list[SpecError]]]:
    """The last contract tried, whether it validates, and the errors on the way."""
    history: list[list[SpecError]] = []
    for attempt in range(1, max_attempts + 2):
        errors = validate(spec, df)
        if not errors:
            return spec, True, history
        history.append(errors)
        if attempt > max_attempts:
            break
        spec = fix(spec, [e.to_dict() for e in errors])
    return spec, False, history


def _equivalent(answer: Any, current: Any) -> bool:
    """The same contract, also when respelled: JSON text, or the other dialect."""
    parsed, errors = parse_spec(answer)
    return parsed is not None and not errors and parsed == parse_spec(current)[0]


def _describe(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def errors_as_json(errors: list[SpecError], indent: int = 2) -> str:
    """The errors exactly as they go back to the model."""
    return json.dumps([e.to_dict() for e in errors], ensure_ascii=False, indent=indent)
