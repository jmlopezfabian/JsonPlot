"""The models, behind one call: a system prompt and a user turn in, text out."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

OLLAMA = "http://localhost:11434/api/chat"


class ProviderUnavailable(RuntimeError):
    """The model could not be reached. Distinct from a bad answer, which is data."""


@dataclass(frozen=True)
class Completion:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    seconds: float
    #: `length` when the window filled up before the answer was finished
    done_reason: str | None = None


class Provider(Protocol):
    name: str
    model: str
    #: Everything besides the prompts that shapes the answer. Part of the
    #: recording key, so changing a parameter is a cache miss.
    params: dict

    def complete(self, system: str, user: str) -> Completion: ...


class Ollama:
    name = "ollama"

    #: The window bounds the prompt and the answer together, and ollama's
    #: default is 4096. The briefing tokenizes to ~3.85k for qwen2.5 and ~4.07k
    #: for gemma4 — same document, different tokenizer — which left the first
    #: ~250 tokens to answer in and the second ~25. Nothing is reported: the
    #: generation stops at the ceiling, and 110 of gemma4's 144 answers came
    #: back empty. Set it wide enough to answer in, and record it in `params`
    #: so a run with a different window is a different condition rather than
    #: the same number.
    CONTEXT = 8192

    def __init__(self, model: str, url: str = OLLAMA, timeout: int = 180,
                 num_ctx: int = CONTEXT, format: str | None = "json",
                 think: bool | None = None):
        self.model = model
        self.url = url
        self.timeout = timeout
        self.params = {"format": format, "temperature": 0, "num_ctx": num_ctx}
        # only what was asked for: these are part of the recording key
        if format is None:
            del self.params["format"]
        if think is not None:
            self.params["think"] = think

    def complete(self, system: str, user: str) -> Completion:
        extra = {k: self.params[k] for k in ("format", "think") if k in self.params}
        payload = json.dumps({
            **extra,
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "options": {"temperature": self.params["temperature"],
                        "num_ctx": self.params["num_ctx"]},
        }).encode()
        req = urllib.request.Request(self.url, payload,
                                     {"Content-Type": "application/json"})
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise ProviderUnavailable(f"ollama unreachable at {self.url}: {exc}") from exc
        return Completion(
            text=body["message"]["content"],
            input_tokens=body.get("prompt_eval_count"),
            output_tokens=body.get("eval_count"),
            seconds=time.perf_counter() - started,
            done_reason=body.get("done_reason"),
        )


def for_model(model: str) -> Provider:
    """The provider that serves `model`. Anything unclaimed goes to ollama."""
    if model.startswith("claude-"):
        raise ProviderUnavailable(f"no provider for {model!r} yet")
    return Ollama(model)
