"""Contracts against code: the same requests, the same model, the same standard.

    uv run evals benchmark                    # replay: tables, no model, no code run
    uv run evals benchmark --live             # ask ollama and run what is missing
    uv run evals benchmark --execute          # run the recorded code again

The contract conditions are scored from `runs/v2-baseline`, as the gate does. The
code conditions have two recordings: what the model answered, and what that code
drew when it was run in the sandbox (`*.drawn.jsonl.gz`). Replay reads the
second and judges it, so it never executes a line a model wrote.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from jsonplot import agent

from .. import dataset, frames, report, score
from ..conditions import first_turn
from ..providers import Ollama
from ..runner import ReplayMiss, Runner
from ..store import RUNS, Record, Store, model_slug, now, prompt_sha
from . import drawn, sandbox

RUN = "v2-matplotlib"
#: gemma4's recording stops at request 133, and has no repair round: the run was
#: stopped. It is scored on the requests it has, against contracts on the same ones.
MODELS = ("qwen2.5:7b-instruct", "gemma4:e4b")
CODE = "matplotlib"
REPAIR = "matplotlib+repair"
#: gemma4 thinks before it writes code unless told not to; asked for JSON it
#: does not. This condition takes the difference out.
NOTHINK = "matplotlib (no thinking)"
CONTRACT_CONDITIONS = ("bare", "briefing", "briefing+repair")

SYSTEM = ("You write Python plotting code. Reply with one Python code block and "
          "nothing else: no explanation.")

PROMPT = """\
Write matplotlib code that draws the chart requested below.

- The data is already loaded in a pandas DataFrame named `df`. Do not load, \
create or make up data.
- matplotlib 3.11, seaborn 0.13, pandas 3.0 and numpy are installed.
- Import every module you use. In pandas 3.0 the month, quarter and year end \
frequencies are 'ME', 'QE' and 'YE', not 'M', 'Q' and 'Y'.
- Draw the chart on a matplotlib figure. Do not save, show or close it.
- Label the axes, and add a legend when there is more than one series. Use the \
title the request names, if it names one.
- Aggregate, filter and derive whatever the request needs from the columns. Only \
if the data cannot answer it at all, write no code and reply with one line, \
`CANNOT: <reason>`.

"""

#: The requests the dataset expects to be rejected, by why. Only the first two
#: are limits for anyone; the third are chart types jsonplot does not have.
REJECTS = {
    "not possible with this data or environment": (
        "reject.map", "reject.wordcloud", "reject.mean_of_text", "reject.empty_filter"),
    "too many categories to read": (
        "reject.color_country", "reject.facet_country", "reject.per_respondent"),
    "a chart type jsonplot lacks": (
        "readme.impossible", "reject.pie", "es.rechazo", "reject.sankey",
        "reject.trendline", "reject.candlestick", "reject.radar", "reject.gauge"),
}
LACKS = REJECTS["a chart type jsonplot lacks"]


def preamble(df: pd.DataFrame) -> str:
    return PROMPT + agent.columns(df)


def repair_turn(pre: str, request: str, code: str, error: str) -> str:
    return (f"{pre}\nRequest: {request}\n\n"
            f"Your code:\n```python\n{code}\n```\n\n"
            f"Running it failed:\n```\n{error.strip()}\n```\n"
            "Send the whole corrected code.")


def extract(raw: str) -> tuple[str | None, bool]:
    """(the code in an answer, whether it declined instead)."""
    blocks = re.findall(r"```[ \t]*(?:python|py|Python)?[ \t]*\n(.*?)(?:```|\Z)", raw, re.S)
    blocks = [b for b in blocks if b.strip() and not b.lstrip().startswith(("pip ", "!pip"))]
    if blocks:
        code = "\n".join(blocks).strip()
        only_comments = all(line.lstrip().startswith("#") or not line.strip()
                            for line in code.splitlines())
        if code.startswith("CANNOT") or (only_comments and "CANNOT" in code):
            return None, True
        return code, False
    if re.match(r"\W*CANNOT\b", raw):
        return None, True
    return raw.strip() or None, False


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Drawn:
    """What each recorded answer drew: append-only, the last entry wins."""

    def __init__(self, path: Path):
        self.path = path
        self.entries: dict[tuple[str, str, int], dict] = {}
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    e = json.loads(line)
                    self.entries[e["item"], e["condition"], e["turn"]] = e

    @classmethod
    def for_model(cls, model: str, run: str = RUN) -> "Drawn":
        return cls(RUNS / run / f"{model_slug(model)}.drawn.jsonl.gz")

    def put(self, entry: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(self.path, "at", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, separators=(",", ":")) + "\n")
        self.entries[entry["item"], entry["condition"], entry["turn"]] = entry

    def compact(self) -> None:
        """One entry per answer, in a file that does not depend on the time."""
        text = "".join(json.dumps(self.entries[k], separators=(",", ":")) + "\n"
                       for k in sorted(self.entries))
        self.path.write_bytes(gzip.compress(text.encode(), mtime=0))


@dataclass
class Result:
    item: dataset.Item
    model: str
    condition: str
    #: no error and no refusal: the caller is handed something
    ran: bool
    right: bool
    #: said outright that it could not be done
    declined: bool = False
    turns: int = 1
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    truncated: int = 0
    empty: int = 0
    stale: int = 0
    why: list = field(default_factory=list)

    @property
    def silent(self) -> bool:
        """Wrong, and nothing says so."""
        return self.ran and not self.right

    @property
    def loud(self) -> bool:
        return not self.ran and not self.right


class Code:
    """The code conditions for one model."""

    def __init__(self, model: str, mode: str, think: bool | None = None,
                 images: Path | None = None):
        self.model, self.mode = model, mode
        self.condition = CODE if think is None else NOTHINK
        self.provider = Ollama(model, timeout=900, format=None, think=think)
        self.store = Store.for_run(RUN, model)
        self.drawn = Drawn.for_model(model)
        self.images = images
        self._frames: dict[str, pd.DataFrame] = {}
        self._gold: dict[str, list] = {}

    def frame(self, name: str) -> pd.DataFrame:
        if name not in self._frames:
            self._frames[name] = frames.load(name)
        return self._frames[name]

    def answer(self, item, condition: str, turn: int, user: str) -> tuple[Record, bool]:
        p = self.provider
        key = prompt_sha(p.name, p.model, p.params, SYSTEM, user)
        rec = self.store.get(item.id, condition, turn)
        if rec is not None and rec.prompt_sha == key:
            return rec, False
        if self.mode != "live":
            if rec is None:
                raise ReplayMiss(f"no recorded answer for {item.id} · {condition} · turn "
                                 f"{turn} · {self.model} in {self.store.path}")
            return rec, True
        done = p.complete(SYSTEM, user)
        rec = Record(item=item.id, condition=condition, turn=turn, provider=p.name,
                     model=p.model, prompt_sha=key, raw=done.text,
                     input_tokens=done.input_tokens, output_tokens=done.output_tokens,
                     seconds=round(done.seconds, 3), recorded_at=now(),
                     done_reason=done.done_reason)
        self.store.put(rec)
        return rec, False

    def outcome(self, item, rec: Record) -> dict:
        """What the answer drew: from the recording, or by running it."""
        code, declined = extract(rec.raw)
        have = self.drawn.entries.get((rec.item, rec.condition, rec.turn))
        fresh = have is not None and have["answer"] == sha(rec.raw)
        if fresh and self.mode != "execute":
            return have
        if self.mode == "replay":
            raise ReplayMiss(f"the answer for {rec.item} · {rec.condition} · turn "
                             f"{rec.turn} · {self.model} was never run; use --execute")
        if declined:
            out = {"status": "declined", "error": "", "figures": []}
        elif code is None:
            out = {"status": "error", "error": "the answer was empty", "figures": []}
        else:
            images = self.images and self.images / model_slug(self.model) / (
                f"{rec.item}.{model_slug(rec.condition)}.{rec.turn}")
            out = sandbox.execute(code, self.frame(item.frame), images=images)
            # a script may decline at run time, by saying so and drawing nothing
            if (out["status"] == "ok" and not drawn.panels(out["figures"])
                    and re.search(r"^\W*CANNOT", out.get("stdout", ""), re.M)):
                out["status"] = "declined"
        entry = {"item": rec.item, "condition": rec.condition, "turn": rec.turn,
                 "answer": sha(rec.raw), "status": out["status"],
                 "error": out["error"], "figures": out["figures"]}
        self.drawn.put(entry)
        return entry

    def recorded(self, items) -> list:
        return [i for i in items if self.store.get(i.id, self.condition, 0) is not None]

    def judge(self, item, out: dict) -> tuple[bool, bool, list]:
        """(ran, right, why not)."""
        ran = out["status"] == "ok"
        if not item.expected_valid:
            return ran, not ran, []
        if not ran:
            return False, False, [out["status"]]
        if item.id not in self._gold:
            self._gold[item.id] = drawn.golds(item, self.frame(item.frame))
        why = drawn.compare(item, out["figures"], self.frame(item.frame),
                            self._gold[item.id])
        return True, not why, why

    def one(self, item, repair: bool) -> Result:
        pre = preamble(self.frame(item.frame))
        rec, stale = self.answer(item, self.condition, 0, first_turn(pre, item.request))
        out = self.outcome(item, rec)
        records, turns = [rec], 1
        if repair and out["status"] == "error":
            code = extract(rec.raw)[0] or ""
            follow = repair_turn(pre, item.request, code, out["error"])
            again, stale_too = self.answer(item, REPAIR, 1, follow)
            stale += stale_too
            out = self.outcome(item, again)
            records.append(again)
            turns = 2
        ran, right, why = self.judge(item, out)
        return Result(
            item, self.model, REPAIR if repair else self.condition, ran, right,
            declined=out["status"] == "declined", turns=turns,
            input_tokens=sum(r.input_tokens or 0 for r in records),
            output_tokens=sum(r.output_tokens or 0 for r in records),
            seconds=sum(r.seconds for r in records),
            truncated=sum(r.done_reason == "length" for r in records),
            empty=sum(not r.raw.strip() for r in records), stale=stale, why=why)


def contracts(model: str, items, conditions_=CONTRACT_CONDITIONS) -> list[Result]:
    """The committed contract recording, in the same terms."""
    from .. import conditions

    store = Store.for_run("v2-baseline", model)
    runner = Runner(Ollama(model), store, mode="replay")
    out = []
    for name in conditions_:
        for r in runner.run(items, conditions.get(name)):
            records = [store.get(r.item.id, name, t) for t in range(r.turns)]
            out.append(Result(
                r.item, model, name, ran=r.outcome.valid, right=r.outcome.scored,
                turns=r.turns,
                input_tokens=sum(x.input_tokens or 0 for x in records),
                output_tokens=sum(x.output_tokens or 0 for x in records),
                seconds=sum(x.seconds for x in records),
                empty=sum(not x.raw.strip() for x in records), stale=r.stale,
                why=r.outcome.mismatches or r.outcome.errors))
    return out


def lenient_contracts(model: str, items) -> dict[str, int]:
    """Contract answers that fail only on what a figure would be forgiven: the
    stacking or orientation nobody asked for, and a histogram's chart drawn as
    bars of counts. They are not forgiven above; this says how many there are."""
    from .. import conditions

    runner = Runner(Ollama(model), Store.for_run("v2-baseline", model), mode="replay")
    dfs = {n: frames.load(n) for n in frames.FRAMES}
    found = {}
    for name in CONTRACT_CONDITIONS:
        n = 0
        for r in runner.run(items, conditions.get(name)):
            o = r.outcome
            if o.scored or not o.valid or not r.item.expected_valid:
                continue
            if all(e["code"] == "WRONG_STYLE" and e["path"] in ("style.stacked",
                                                              "style.orientation")
                   for e in o.mismatches) and not _asked_style(r.item, o.mismatches):
                n += 1
            elif any(g.get("viz_type") == "hist" for g in r.item.gold):
                n += _counts_by_value(o.spec, r.item, dfs[r.item.frame])
        found[name] = n
    return found


def _asked_style(item, mismatches) -> bool:
    asked = item.gold[0].get("style", {})
    paths = {e["path"] for e in mismatches}
    return (("style.orientation" in paths and asked.get("orientation") == "horizontal")
            or ("style.stacked" in paths and bool(asked.get("stacked")
                                                  or "side by side" in item.request)))


def _counts_by_value(spec, item, df) -> bool:
    import jsonplot as jp

    bars = {"viz_type": "bar", "data": item.gold[0].get("data", {}), "encoding": {
        "x": {"field": item.gold[0]["encoding"]["x"]["field"]},
        "y": {"aggregate": "count"}}}
    try:
        return score._same_frame(jp.build_frame(spec, df), jp.build_frame(bars, df),
                                 ordered=False)
    except Exception:
        return False


# -- tables -------------------------------------------------------------------

ORDER = (*CONTRACT_CONDITIONS, CODE, REPAIR, NOTHINK)
PAIRS = ((CODE, "bare"), (CODE, "briefing"), (CODE, "briefing+repair"), (REPAIR, "briefing+repair"),
         (NOTHINK, "briefing"))


def _cells(results: list[Result]) -> dict[tuple[str, str], dict[str, Result]]:
    cells: dict = {}
    for r in results:
        cells.setdefault((r.model, r.condition), {})[r.item.id] = r
    return cells


def _rows(cells):
    models = list(dict.fromkeys(m for m, _ in cells))
    for model in models:
        for name in ORDER:
            if (model, name) in cells:
                yield model, name, list(cells[model, name].values())


def _md(head: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(head) + " |",
           "| --- | --- |" + " ---: |" * (len(head) - 2)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def _p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def tables(results: list[Result]) -> str:
    total = len({r.item.id for r in results})
    rejects = sum(not i for i in {r.item.id: r.item.expected_valid for r in results}.values())
    cells = _cells(results)
    answerable = [r for r in results if r.item.expected_valid]
    n = len({r.item.id for r in answerable})
    parts = [f"### Answerable requests ({n})"]
    rows = []
    for model, name, got in _rows(_cells(answerable)):
        rows.append([f"`{model}`", name, sum(r.ran for r in got),
                     sum(r.right for r in got), sum(r.silent for r in got),
                     sum(r.loud for r in got), sum(r.declined for r in got)])
    parts.append(_md(["model", "condition", "ran", "right chart", "silent wrong",
                      "loud failure", "of which declined"], rows))

    parts.append("### Right chart, paired")
    rows = []
    paired = _cells(answerable)
    for model in dict.fromkeys(m for m, _ in paired):
        for code, contract in PAIRS:
            if (model, code) not in paired or (model, contract) not in paired:
                continue
            a = {i: r.right for i, r in paired[model, contract].items()}
            b = {i: r.right for i, r in paired[model, code].items()}
            lost, gained, p = report.mcnemar(a, b)
            s = {i: r.silent for i, r in paired[model, contract].items()}
            t = {i: r.silent for i, r in paired[model, code].items()}
            fewer, more, ps = report.mcnemar(s, t)
            rows.append([f"`{model}`", f"{contract} vs {code}",
                         f"{sum(a.values()) - sum(b.values()):+d}", lost, gained, _p(p),
                         f"{sum(s.values()) - sum(t.values()):+d}", _p(ps)])
    parts.append(_md(["model", "contract vs code", "right: contract − code",
                      "only contract", "only code", "p", "silent wrong: contract − code",
                      "p "], rows))

    parts.append(f"### Requests the dataset expects to be rejected ({rejects}): charts handed back")
    rows = []
    for model, name, got in _rows(cells):
        by = {r.item.id: r for r in got}
        rows.append([f"`{model}`", name] + [
            f"{sum(by[i].ran for i in ids if i in by)}/{sum(i in by for i in ids)}"
            for ids in REJECTS.values()])
    parts.append(_md(["model", "condition", *REJECTS], rows))

    parts.append(f"### All {total} requests")
    rows = []
    for model, name, got in _rows(cells):
        right = sum(r.right for r in got)
        drawn_lacking = sum(r.ran for r in got if r.item.id in LACKS)
        code = name not in CONTRACT_CONDITIONS
        rows.append([f"`{model}`", name,
                     f"{right}–{right + drawn_lacking}" if code else right,
                     sum(r.silent for r in got if r.item.id not in LACKS)
                     if code else sum(r.silent for r in got)])
    parts.append(_md(["model", "condition", "right outcome", "silent wrong"], rows))

    parts.append(f"### Cost per request (mean over {total})")
    rows = []
    for model, name, got in _rows(cells):
        rows.append([f"`{model}`", name,
                     round(sum(r.input_tokens for r in got) / len(got)),
                     round(sum(r.output_tokens for r in got) / len(got)),
                     f"{sum(r.seconds for r in got) / len(got):.1f}",
                     sum(r.turns > 1 for r in got), sum(r.empty for r in got),
                     sum(r.truncated for r in got)])
    parts.append(_md(["model", "condition", "prompt tokens", "output tokens", "seconds",
                      "repaired", "empty answers", "cut off"], rows))

    why = Counter((r.model, r.condition, r.why[0].get("code") if isinstance(r.why[0], dict)
                   else r.why[0])
                  for r in answerable if r.why and r.condition in (CODE, REPAIR))
    parts.append("### Why code answers were not right")
    codes = sorted({c for *_, c in why})
    rows = [[f"`{m}`", c, *[why[m, c, k] for k in codes]]
            for m, c, _ in _rows(_cells([r for r in answerable
                                          if r.condition in (CODE, REPAIR)]))]
    parts.append(_md(["model", "condition", *codes], rows))
    return "\n\n".join(parts)


def detail(results: list[Result]) -> list[dict]:
    return [{"model": r.model, "condition": r.condition, "item": r.item.id,
             "ran": r.ran, "right": r.right, "declined": r.declined, "why": r.why}
            for r in results]


def main(args) -> int:
    ds = dataset.load("v2")
    items = ds.select(ids=args.items)
    mode = "live" if args.live else "execute" if args.execute else "replay"
    everything: list[Result] = []
    for model in args.model:
        results: list[Result] = []
        passes = [(Code(model, mode, images=args.images), False),
                  (None, True)]
        if model.startswith("gemma4") and mode == "live":
            passes.append((Code(model, mode, think=False, images=args.images), False))
        first = passes[0][0]
        asked = items if mode == "live" else first.recorded(items)
        if not asked:
            print(f"evals: nothing recorded for {model} in {first.store.path}")
            return 3
        if len(asked) < len(items):
            print(f"## {model}: {len(asked)} of {len(items)} requests recorded, "
                  "no repair round\n")
            passes = passes[:1]
        else:
            print(f"## {model}\n")
        try:
            for runner, repair in passes:
                runner = runner or first
                for n, item in enumerate(asked, 1):
                    r = runner.one(item, repair)
                    results.append(r)
                    if mode != "replay":
                        print(f"{model} · {r.condition} {n:>3}/{len(asked)} "
                              f"{'ok  ' if r.right else 'FAIL'} {item.id} "
                              f"{r.seconds:.0f}s {r.why[:1] or ''}", flush=True)
            results += contracts(model, asked)
        except (ReplayMiss, sandbox.SandboxUnavailable) as exc:
            print(f"evals: {exc}")
            return 3
        print(tables(results))
        if stale := sum(r.stale for r in results):
            print(f"\n{stale} answer(s) were given to a prompt that has since changed.")
        print("\nContract answers that fail only on what a figure is forgiven: "
              f"{lenient_contracts(model, asked)}\n")
        everything += results
    if args.out:
        args.out.write_text(json.dumps(detail(everything), indent=1), encoding="utf-8")
    return 0
