"""Is the figure the chart that was asked for?

The counterpart of `score.compare`, for a drawing instead of a contract. The gold
contract is reduced to the frame that should be drawn (`jp.build_frame`, as for
contracts), the figure to its marks (`child.describe`), and the two must agree on
chart type, on which column plays which role, on the aggregated numbers and on
which rows were kept. Order counts where the request asked for one, and on a time
axis.

Presentation is not judged: colours, bar widths and offsets, number and date
formats, legends, gridlines, annotations. Where a reading is in doubt it is
settled in the figure's favour: stacked or grouped, and vertical or horizontal,
are only held against it when the request says which.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd

import jsonplot as jp

from ..dataset import Item

#: Plotted numbers may be rounded (to cents, say) on the way to the figure.
RTOL, ATOL = 5e-4, 6e-3

_FREQ = {"day": "D", "week": "W", "month": "M", "quarter": "Q", "year": "Y"}
_MONTHS = {name: i + 1 for i, name in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split())}
_MONTHS |= {name: i + 1 for i, name in enumerate(
    "ene feb mar abr may jun jul ago sep oct nov dic".split())}
_SCALES = ((1e3, r"thousand|\(k\)|\bin k\b|\(\$?k\)|\(miles\)"),
           (1e6, r"million|\(m\)|\bin m\b|\(\$?m\)"))


class Mismatch(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code, self.detail = code, detail


@dataclass(frozen=True)
class Gold:
    spec: object
    frame: pd.DataFrame
    viz: str
    unit: str | None            # the time unit of x
    check: dict
    request: str

    def role(self, name: str):
        return getattr(self.spec.encoding, name)

    @property
    def split(self) -> str | None:
        """The frame column that separates series: colour or line/marker style."""
        return next((r for r in ("color", "style") if r in self.frame.columns), None)


def golds(item: Item, df: pd.DataFrame) -> list[Gold]:
    out = []
    for contract in item.gold:
        spec = jp.resolve(contract, df).spec
        dump = spec.model_dump(mode="json", exclude_none=True)
        x = spec.encoding.x
        if spec.viz_type == "hist" and x is not None:
            dump["encoding"]["x"].pop("bin", None)
        unit = x.time_unit if x is not None else None
        out.append(Gold(spec, jp.build_frame(dump, df), spec.viz_type,
                        getattr(unit, "value", unit), item.check, item.request))
    return out


def compare(item: Item, figures: list[dict], df: pd.DataFrame,
            gold: list[Gold] | None = None) -> list[dict]:
    """Why the figures answer none of the golds; empty when they answer one."""
    first: Mismatch | None = None
    best = -1
    for g in gold or golds(item, df):
        reached = [0]
        try:
            _match(g, figures, reached)
            return []
        except Mismatch as exc:
            if reached[0] > best:                  # the gold it came closest to
                best, first = reached[0], exc
    return [{"code": first.code, "path": "", "message": first.detail}]


def panels(figures: list[dict]) -> list[dict]:
    """The axes that show data, each with its figure's titles attached."""
    out = []
    for f, figure in enumerate(figures):
        for a, ax in enumerate(figure["axes"]):
            if ax["colorbar"] or not any(_is_data(m) for m in ax["marks"]):
                continue
            out.append({**ax, "figure": f, "index": a,
                        "suptitle": figure["suptitle"], "figlegend": figure["legend"],
                        "supx": figure["supx"], "supy": figure["supy"]})
    return out


def _is_data(mark: dict) -> bool:
    if mark["kind"] == "segments":
        return False
    if mark["kind"] == "bar":
        return mark["value"] not in (None, 0.0)
    if mark["kind"] == "line":
        # seaborn leaves an empty error bar on every bar it draws from one value
        return (any(v is not None for v in mark["x"])
                and any(v is not None for v in mark["y"]))
    return True


def _match(g: Gold, figures: list[dict], reached: list[int]) -> None:
    shown = panels(figures)
    if not shown:
        raise Mismatch("BLANK", "nothing was drawn")
    reached[0] = 1
    if g.spec.layers:
        _layers(g, shown)
    else:
        shown = _merge_twins(shown)
        if "facet" in g.frame.columns:
            _facets(g, shown, reached)
        else:
            if len(shown) != 1:
                if not all(_passes(g, p) for p in shown):
                    raise Mismatch("WRONG_PANELS", f"{len(shown)} charts for one request")
            _panel(g, shown[0], g.frame, reached)
    _checks(g, shown)


def _passes(g: Gold, panel: dict) -> bool:
    try:
        _panel(g, panel, g.frame, [0])
        return True
    except Mismatch:
        return False


def _merge_twins(shown: list[dict]) -> list[dict]:
    out: list[dict] = []
    for p in shown:
        host = next((q for q in out if q["figure"] == p["figure"]
                     and p["index"] in q["twins"]), None)
        if host is None:
            out.append({**p})
        else:
            host["marks"] = host["marks"] + p["marks"]
            host["legend"] = host["legend"] + p["legend"]
            host["y2"] = p["y"]
    return out


# -- names, positions and numbers -----------------------------------------

def _norm(value) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def _float(value) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace("−", "-").replace(",", "")
    try:
        return float(text)
    except ValueError:
        return None


def _period(value, unit: str, years: list[int]) -> pd.Period | None:
    """A drawn x as the period it names, however it is written."""
    freq = _FREQ[unit]
    only = years[0] if len(years) == 1 else None
    text = re.sub(r"\s+", " ", str(value)).strip()
    make = lambda stamp: pd.Timestamp(stamp).round("min").to_period(freq)  # noqa: E731
    try:
        if isinstance(value, (int, float)) or re.fullmatch(r"-?\d+(\.0)?", text):
            n = int(float(text))
            if 1990 <= n <= 2100:
                return make(f"{n}-01-01") if unit == "year" else None
            if only and unit == "month" and 1 <= n <= 12:
                return make(f"{only}-{n:02d}-01")
            if only and unit == "quarter" and 1 <= n <= 4:
                return make(f"{only}-{3 * n - 2:02d}-01")
            return None
        if m := (re.fullmatch(r"(\d{4})[- ]?Q([1-4])", text, re.I)
                 or re.fullmatch(r"(\d{4}) ?- ?Q?([1-4])", text) if unit == "quarter"
                 else None):
            return make(f"{m[1]}-{3 * int(m[2]) - 2:02d}-01")
        if m := re.fullmatch(r"Q([1-4])[- ]?(\d{4})?", text, re.I):
            year = m[2] or only
            return make(f"{year}-{3 * int(m[1]) - 2:02d}-01") if year else None
        if m := re.fullmatch(r"\((\d{4})(?:\.0)?, (\d{1,2})(?:\.0)?\)", text):
            year, n = int(m[1]), int(m[2])
            if unit == "month":
                return make(f"{year}-{n:02d}-01")
            if unit == "quarter":
                return make(f"{year}-{3 * n - 2:02d}-01")
            if unit == "week":
                return make(pd.Timestamp.fromisocalendar(year, n, 1))
            return None
        if m := re.fullmatch(r"(\d{4})[- ]?W(\d{1,2})", text, re.I):
            return make(pd.Timestamp.fromisocalendar(int(m[1]), int(m[2]), 1))
        if unit == "week" and (m := re.fullmatch(r"(\d{4}-\d\d-\d\d)/(\d{4}-\d\d-\d\d)", text)):
            return make(m[1])
        if m := re.fullmatch(r"([A-Za-zé]{3,})\.?(?:[ \-,']+(\d{2}|\d{4}))?", text):
            month = _MONTHS.get(m[1][:3].lower())
            year = m[2] or only
            if not month or not year:
                return None
            year = int(year) + (2000 if len(str(year)) == 2 else 0)
            return make(f"{year}-{month:02d}-01")
        if m := re.fullmatch(r"(\d{1,2})[/-](\d{4})", text):
            return make(f"{m[2]}-{int(m[1]):02d}-01")
        if not re.match(r"\d{4}\b", text):
            return None
        return make(text)
    except (ValueError, OverflowError):
        return None


def _key(value, g: Gold, names: dict[str, str]):
    """A drawn category as the gold's own name for it, or None."""
    if value is None:
        return None
    if g.unit:
        years = sorted({t.year for t in pd.to_datetime(g.frame["x"])})
        found = _period(value, g.unit, years)
        return None if found is None else str(found)
    if _norm(value) in names:
        return names[_norm(value)]
    number = _float(value)
    if number is not None and _norm(f"{number:g}") in names:
        return names[_norm(f"{number:g}")]
    return None


def _names(values) -> dict[str, str]:
    out = {}
    for v in values:
        label = f"{v:g}" if isinstance(v, (float, np.floating)) else str(v)
        out[_norm(label)] = label
    return out


def _gold_keys(g: Gold, column: pd.Series) -> list[str]:
    if g.unit:
        return [str(pd.Timestamp(v).to_period(_FREQ[g.unit])) for v in column]
    return [f"{v:g}" if isinstance(v, (float, np.floating)) else str(v) for v in column]


def _close(a, b) -> bool:
    try:
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError):
        return False                        # text where a number should be
    return bool(np.allclose(a, b, rtol=RTOL, atol=ATOL))


def _factors(panel: dict) -> list[float]:
    """1, and the unit the labels say the numbers are in."""
    said = _norm(" ".join([panel["title"], panel["suptitle"], panel["x"]["label"],
                           panel["y"]["label"], panel.get("y2", {}).get("label", "")]))
    return [1.0] + [f for f, pattern in _SCALES if re.search(pattern, said)]


# -- series -------------------------------------------------------------------

@dataclass
class Series:
    name: str | None            # a category of the split column, if it says one
    keys: list                  # alternatives: each a list of drawn categories
    values: list[float]
    positions: list[float]      # where along the axis each value sits
    style: tuple = ()
    stacked: bool = False


def _category(text: str, names: dict[str, str]) -> str | None:
    text = _norm(text)
    if text in names:
        return names[text]
    found = [v for k, v in names.items()
             if re.search(rf"(?<![\w]){re.escape(k)}(?![\w])", text)]
    return found[0] if len(found) == 1 else None


def _series_name(label: str, color: str, panel: dict, names: dict[str, str]) -> str | None:
    if not names:
        return None
    if label and not label.startswith("_"):
        if (found := _category(label, names)) is not None:
            return found
    for entry in panel["legend"] + panel["figlegend"]:
        if color and entry["color"] == color:
            if (found := _category(entry["label"], names)) is not None:
                return found
    return None


def _bar_series(g: Gold, panel: dict, bars: list[dict], horizontal: bool,
                split: dict[str, str]) -> list[Series]:
    axis = panel["y" if horizontal else "x"]
    ticks = {round(float(k), 6): v for k, v in axis["ticks"]}
    groups: dict = {}
    for bar in bars:
        name = _series_name(bar["label"], bar["color"], panel, split)
        if not split:
            key = ()
        elif name is not None:
            key = (name,)
        else:
            key = (bar["group"], bar["color"])
        groups.setdefault(key, (name, []))[1].append(bar)

    stacked = any(abs(b["bottom"] or 0) > ATOL for b in bars)
    everyone = [m for _, members in groups.values() for m in members]
    out = []
    for name, members in groups.values():
        members = sorted(members, key=lambda b: b["pos"])
        keys = [[b["tick"] for b in members], [b["at"] for b in members],
                [b.get("near", b["tick"]) for b in members],
                [b["start"] for b in members]]
        # bars set side by side on a numeric or date axis sit off their category:
        # the middle of the cluster is where it is
        if len(groups) > 1 and len({len(m) for _, m in groups.values()}) == 1:
            width = max(len(members), 1)
            ordered = sorted(everyone, key=lambda b: b["pos"])
            size = len(groups)
            if len(ordered) == width * size:
                centres = [float(np.mean([b["pos"] for b in ordered[i:i + size]]))
                           for i in range(0, len(ordered), size)]
                keys.append([ticks.get(round(c, 6)) for c in centres])
                keys.append([ordered[i]["at"] for i in range(0, len(ordered), size)])
        out.append(Series(name, keys, [_float(b["value"]) for b in members],
                          [b["pos"] for b in members], stacked=stacked))
    return out


def _line_series(panel: dict, marks: list[dict], split: dict[str, str],
                 horizontal: bool = False) -> list[Series]:
    out = []
    for m in marks:
        xs, ys = (m["y"], m["x"]) if horizontal else (m["x"], m["y"])
        keys = [xs] + ([m["xticks"]] if m.get("xticks") else [])
        ys = [_float(v) if v is not None else None for v in ys]
        out.append(Series(_series_name(m["label"], m["color"], panel, split), keys,
                          ys, list(range(len(xs))), style=(m["linestyle"], m["dash"])))
    return out


def _fill_series(panel: dict, marks: list[dict], split: dict[str, str]) -> list[Series]:
    out = []
    for m in marks:
        values = [None if _float(a) is None or _float(b) is None else _float(b) - _float(a)
                  for a, b in zip(m["lo"], m["hi"])]
        out.append(Series(_series_name(m["label"], m["color"], panel, split), [m["x"]],
                          values, list(range(len(values))),
                          stacked=any(abs(v or 0) > ATOL for v in m["lo"])))
    return out


def _points_of(g: Gold, series: Series, names: dict[str, str]) -> list[tuple] | None:
    """(category, value) in drawn order, by whichever reading of the axis fits."""
    for keys in series.keys:
        found = [_key(k, g, names) for k in keys]
        if g.unit:
            found = _counted_on(found, _FREQ[g.unit])
        pairs = [(k, v) for k, v in zip(found, series.values)]
        if any(k is None and v not in (None, 0.0) for k, v in pairs):
            continue
        pairs = [(k, v) for k, v in pairs if k is not None and v is not None]
        if len({k for k, _ in pairs}) == len(pairs):
            yield pairs


def _counted_on(found: list, freq: str) -> list:
    """An axis that labels only some of its periods, as a reader counts on from
    them: the labelled ones must be evenly one period apart."""
    anchors = {i: pd.Period(k, freq) for i, k in enumerate(found) if k is not None}
    if len(anchors) == len(found) or len(anchors) < 2:
        return found
    starts = {p - i for i, p in anchors.items()}
    if len(starts) != 1:
        return found
    start = starts.pop()
    return [str(start + i) for i in range(len(found))]


def _match_series(g: Gold, frame: pd.DataFrame, series: list[Series], column: str,
                  factors: list[float], ordered: str | None, horizontal: bool,
                  inverted: bool) -> list[tuple[str | None, Series]]:
    """Pair every drawn series with a gold group, by numbers and categories."""
    keys = _gold_keys(g, frame["x"]) if "x" in frame else [""] * len(frame)
    values = frame[column].to_numpy(float)
    parts = frame[g.split].astype(str).tolist() if g.split and column == "y" else None
    wanted: dict = {}
    order: list[str] = []
    for i, (k, v) in enumerate(zip(keys, values)):
        if math.isnan(v):
            continue
        wanted.setdefault(parts[i] if parts else None, {})[k] = v
        if k not in order:
            order.append(k)
    if len(series) != len(wanted):
        raise Mismatch("WRONG_SERIES",
                       f"{len(series)} series drawn, {len(wanted)} expected")
    names = _names(pd.unique(frame["x"])) if not g.unit and "x" in frame else {}

    pairs: list = []
    free = dict(wanted)
    for s in sorted(series, key=lambda s: s.name is None):
        readings = list(_points_of(g, s, names))
        if not readings:
            raise Mismatch("WRONG_FIELD", f"x shows {s.keys[0][:4]}, not the categories "
                                          f"asked for ({order[:4]})")
        candidates = [s.name] if s.name is not None and s.name in free else (
            [] if s.name is not None and parts else list(free))
        match, why = None, None
        for name, factor, points in itertools.product(candidates, factors, readings):
            target = free[name]
            drawn = {k: v * factor for k, v in points}
            # a zero where the data has no rows says the same as leaving it out
            drawn = {k: v for k, v in drawn.items() if k in target or abs(v) > ATOL}
            if set(drawn) != set(target):
                why = Mismatch("WRONG_ROWS", f"{len(drawn)} categories drawn, "
                                             f"{len(target)} expected")
                continue
            if not _close([drawn[k] for k in target], list(target.values())):
                first = next(k for k in target if not _close(drawn[k], target[k]))
                why = Mismatch("WRONG_VALUES", f"{first}: drew {drawn[first]:.6g}, "
                                               f"expected {target[first]:.6g}")
                continue
            match = (name, [k for k, _ in points if k in target])
            break
        if match is None:
            raise why or Mismatch("WRONG_SERIES", f"no group is called {s.name!r}")
        name, sequence = match
        free.pop(name)
        pairs.append((name, s))
        if ordered == "time":
            stamps = [pd.Period(k, _FREQ[g.unit]) for k in sequence]
            if stamps != sorted(stamps):
                raise Mismatch("WRONG_ORDER", "the periods are not in time order")
        elif ordered == "asked":
            expected = [k for k in order if k in sequence]
            # reading order: left to right, or for horizontal bars either way
            # up: the idiom that puts the biggest at the bottom is common
            flipped = sequence[::-1]
            if sequence != expected and not ((horizontal or inverted) and flipped == expected):
                raise Mismatch("WRONG_ORDER", f"drawn {sequence[:5]}, asked {expected[:5]}")
    return pairs


# -- one panel against the gold -----------------------------------------------

def _split_names(g: Gold, frame: pd.DataFrame) -> dict[str, str]:
    return _names(pd.unique(frame[g.split])) if g.split else {}


def _panel(g: Gold, panel: dict, frame: pd.DataFrame, reached: list[int]) -> None:
    kinds: dict[str, list[dict]] = {}
    for m in panel["marks"]:
        if not _is_data(m):
            continue
        kind = m["kind"]
        if kind == "line" and (m["linestyle"] in ("None", "none", "", " ")):
            kind = "scatterline"
        kinds.setdefault(kind, []).append(m)
    if "wedge" in kinds:
        raise Mismatch("WRONG_VIZ_TYPE", "a pie chart")
    viz = g.viz
    if viz == "bar":
        _bars(g, panel, frame, kinds, reached)
    elif viz == "line":
        _lines(g, panel, frame, kinds, reached)
    elif viz == "area":
        _areas(g, panel, frame, kinds, reached)
    elif viz == "scatter":
        _scatter(g, panel, frame, kinds, reached)
    elif viz == "hist":
        _hist_panel(g, panel, frame, kinds, reached)
    elif viz == "box":
        _boxes(g, panel, frame, kinds, reached)
    elif viz == "violin":
        _violins(g, panel, frame, kinds, reached)
    elif viz == "heatmap":
        _heatmap(g, frame, kinds, reached)
    else:
        raise Mismatch("UNSCORABLE", f"no reading for `{viz}`")


def _only(kinds: dict, wanted: set[str], decoration: set[str] = frozenset()) -> None:
    extra = set(kinds) - wanted - decoration - {"segments"}
    if not set(kinds) & wanted:
        raise Mismatch("WRONG_VIZ_TYPE", f"expected {sorted(wanted)}, drew {sorted(kinds)}")
    if extra:
        raise Mismatch("EXTRA_MARKS", f"also drew {sorted(extra)}")


def _is_horizontal(bars: list[dict]) -> bool:
    return all(b["horizontal"] for b in bars)


def _outline(mark: dict, bars: list[dict]) -> bool:
    """A line over the bars that repeats their heights is decoration."""
    heights = [b["value"] for b in bars]
    return all(v is not None and any(_close(v, h) for h in heights) for v in mark["y"])


def _error_bar(mark: dict, horizontal: bool) -> bool:
    """A segment across one category: the spread around a bar's height."""
    along = mark["y" if horizontal else "x"]
    return len({str(v) for v in along if v is not None}) == 1


def _bars(g, panel, frame, kinds, reached) -> None:
    bars = kinds.get("bar", [])
    if not bars and "hist" in kinds:
        raise Mismatch("WRONG_VIZ_TYPE", "a histogram, not bars of the aggregate")
    if bars and "line" in kinds:
        kinds = {**kinds, "line": [m for m in kinds["line"] if not _outline(m, bars)
                                   and not _error_bar(m, _is_horizontal(bars))]}
        if not kinds["line"]:
            del kinds["line"]
    _only(kinds, {"bar"})
    reached[0] = 2
    horizontal = _is_horizontal(bars)
    split = _split_names(g, frame)
    series = _bar_series(g, panel, bars, horizontal, split)
    ordered = ("time" if g.unit else
               "asked" if g.spec.data.sort is not None else None)
    inverted = panel["y" if horizontal else "x"]["inverted"]
    _match_series(g, frame, series, "y", _factors(panel), ordered, horizontal, inverted)
    reached[0] = 3
    wants = getattr(g.spec.style, "orientation", None)
    if getattr(wants, "value", wants) == "horizontal" and not horizontal:
        raise Mismatch("WRONG_STYLE", "horizontal bars were asked for")
    if split and len(series) > 1:
        stacked = any(s.stacked for s in series)
        if g.spec.style.stacked and not stacked:
            raise Mismatch("WRONG_STYLE", "stacked bars were asked for")
        if stacked and re.search(r"side by side", g.request, re.I):
            raise Mismatch("WRONG_STYLE", "bars side by side were asked for")


def _styles_differ(pairs) -> None:
    styles = [s.style for _, s in pairs]
    if len(set(styles)) != len(styles):
        raise Mismatch("WRONG_STYLE", "a dash pattern per series was asked for")


def _lines(g, panel, frame, kinds, reached) -> None:
    lines = kinds.get("line", [])
    if "bar" in kinds:
        raise Mismatch("WRONG_VIZ_TYPE", "bars, not a line")
    # shading from the baseline up makes it an area chart; a band around the
    # line (seaborn's interval) is decoration, and so are markers on it
    if any(all(v is not None and abs(v) <= ATOL for v in f["lo"])
           for f in kinds.get("fill", [])):
        raise Mismatch("WRONG_VIZ_TYPE", "a filled area, not a line")
    _only(kinds, {"line"}, {"scatterline", "points", "fill"})
    reached[0] = 2
    split = _split_names(g, frame)
    series = _line_series(panel, lines, split)
    ordered = "time" if g.unit else None
    pairs = _match_series(g, frame, series, "y", _factors(panel), ordered, False, False)
    reached[0] = 3
    if g.split == "style" and len(pairs) > 1:
        _styles_differ(pairs)


def _areas(g, panel, frame, kinds, reached) -> None:
    fills = kinds.get("fill", [])
    if not fills:
        raise Mismatch("WRONG_VIZ_TYPE", f"no filled area: drew {sorted(kinds)}")
    _only(kinds, {"fill"}, {"line", "scatterline", "points"})
    reached[0] = 2
    split = _split_names(g, frame)
    series = _fill_series(panel, fills, split)
    _match_series(g, frame, series, "y", _factors(panel), "time" if g.unit else None,
                  False, False)
    reached[0] = 3
    if split and len(series) > 1 and g.spec.style.stacked and not any(
            s.stacked for s in series):
        raise Mismatch("WRONG_STYLE", "stacked areas were asked for")


# -- scatter --------------------------------------------------------------------

def _scatter(g, panel, frame, kinds, reached) -> None:
    clouds = kinds.get("points", [])
    for line in kinds.get("scatterline", []):
        clouds = clouds + [{"x": line["x"], "y": line["y"], "label": line["label"],
                            "colors": [line["color"]], "array": None, "sizes": [36.0],
                            "paths": [hash(line["marker"])]}]
    if not clouds:
        raise Mismatch("WRONG_VIZ_TYPE", f"no points: drew {sorted(kinds)}")
    _only(kinds, {"points", "scatterline"})
    reached[0] = 2
    points = []
    for i, c in enumerate(clouds):
        n = len(c["x"])
        pick = lambda seq, j: seq[j % len(seq)] if seq else None          # noqa: E731
        for j in range(n):
            x, y = _float(c["x"][j]), _float(c["y"][j])
            if x is None or y is None:
                continue
            color = pick(c["colors"], j)
            array = c["array"][j] if c["array"] and len(c["array"]) == n else None
            points.append((round(x, 3), round(y, 3), color, array,
                           pick(c["sizes"], j), pick(c["paths"], j), i))
    wanted = frame.dropna(subset=["x", "y"])
    gx, gy = wanted["x"].to_numpy(float), wanted["y"].to_numpy(float)
    target = Counter(zip(np.round(gx, 3).tolist(), np.round(gy, 3).tolist()))
    if Counter((p[0], p[1]) for p in points) != target:
        raise Mismatch("WRONG_VALUES", f"{len(points)} points drawn that are not the "
                                       f"{len(wanted)} expected")
    reached[0] = 3

    has_array = any(p[3] is not None for p in points)
    colors = {p[2] for p in points}
    color = g.role("color")
    if color is not None and g.frame["color"].dtype.kind in "if":
        if not has_array:
            raise Mismatch("WRONG_CHANNELS", "no colour scale for the third column")
        _monotone(points, 3, wanted, "color")
    elif color is not None:
        _partition(points, lambda p: (p[3] if has_array else p[2]), wanted, "color",
                   panel, clouds)
    elif (has_array and len({p[3] for p in points}) > 1) or len(colors) > 1:
        raise Mismatch("WRONG_CHANNELS", "points coloured by something not asked for")
    sizes = {p[4] for p in points}
    if "size" in wanted:
        if len(sizes) < 2:
            raise Mismatch("WRONG_CHANNELS", "marker size does not vary")
        _monotone(points, 4, wanted, "size")
    elif len(sizes) > 1:
        raise Mismatch("WRONG_CHANNELS", "marker size varies, not asked for")
    if "style" in wanted:
        _partition(points, lambda p: p[5], wanted, "style", panel, clouds)
    elif len({p[5] for p in points}) > 1:
        raise Mismatch("WRONG_CHANNELS", "marker shapes vary, not asked for")


def _monotone(points, index, wanted, column) -> None:
    """The drawn size or colour rises with the column it stands for."""
    drawn = sorted((p[0], p[1], p[index] if p[index] is not None else -math.inf)
                   for p in points)
    gold = sorted(zip(np.round(wanted["x"].to_numpy(float), 3),
                      np.round(wanted["y"].to_numpy(float), 3),
                      wanted[column].to_numpy(float)))
    pairs = sorted((g[2], d[2]) for g, d in zip(gold, drawn))
    values = [d for _, d in pairs]
    span = (max(values) - min(values)) or 1.0
    if any(b < a - 1e-6 * span for a, b in zip(values, values[1:])):
        raise Mismatch("WRONG_FIELD", f"`{column}` does not follow {column}'s column")


def _partition(points, group_of, wanted, column, panel, clouds) -> None:
    drawn: dict = {}
    for p in points:
        drawn.setdefault(group_of(p), Counter())[(p[0], p[1])] += 1
    gold: dict = {}
    for x, y, name in zip(np.round(wanted["x"].to_numpy(float), 3),
                          np.round(wanted["y"].to_numpy(float), 3),
                          wanted[column].astype(str)):
        gold.setdefault(name, Counter())[(x, y)] += 1
    if len(drawn) != len(gold) or any(c not in gold.values() for c in drawn.values()):
        raise Mismatch("WRONG_FIELD", f"the groups drawn are not those of the {column} "
                                      f"column")
    names = _names(gold)
    for group, members in drawn.items():
        truth = next(k for k, v in gold.items() if v == members)
        ids = {p[6] for p in points if group_of(p) == group}
        label = clouds[ids.pop()]["label"] if len(ids) == 1 else ""
        said = _series_name(label, group if isinstance(group, str) else "", panel, names)
        if said is not None and said != truth:
            raise Mismatch("WRONG_FIELD", f"the group labelled {said!r} is {truth!r}")


# -- distributions ----------------------------------------------------------

def _multiset(values) -> np.ndarray:
    return np.sort(np.asarray(values, dtype=float))


def _same_values(a, b) -> bool:
    a, b = _multiset(a), _multiset(b)
    return len(a) == len(b) and _close(a, b)


def _shared_cells(series: list[list[dict]]) -> list[list[tuple]] | None:
    """The bins behind histogram bars drawn side by side or narrowed: each bar
    covers only part of its bin, so the bins come from the spacing instead.

    One list of (lo, hi, height, closed) per series; empty bins are not drawn.
    """
    rows = [np.array(sorted((b["pos"], b["value"]) for b in members), dtype=float)
            for members in series]
    if min(map(len, rows)) < 2:
        return None
    pitch = min(np.diff(r[:, 0]).min() for r in rows)
    if pitch <= 0:
        return None
    first = min(r[0, 0] for r in rows)
    places = [np.round((r[:, 0] - first) / pitch) for r in rows]
    origin = first + np.mean([(r[:, 0] - first - k * pitch).mean()
                              for r, k in zip(rows, places)])
    # positions are recorded rounded: do not lose a value on an outer edge
    slack = pitch * 1e-6
    last = max(k.max() for k in places)
    return [[(origin + (k - 0.5) * pitch - (slack if k == 0 else 0),
              origin + (k + 0.5) * pitch + (slack if k == last else 0), h, "left")
             for k, h in zip(ks, r[:, 1])] for ks, r in zip(places, rows)]


def _bins_from_bars(bars: list[dict], horizontal: bool, panel: dict) -> list[tuple]:
    """(lo, hi, height) per bar, from the positions or the interval labels."""
    out = []
    for b in bars:
        lo, hi = _float(b["lo"]), _float(b["hi"])
        label = b["tick"]
        closed = "left"
        if label is not None and isinstance(b["at"], (str, int, float)):
            if m := re.fullmatch(r"[\[(]\s*(-?[\d.]+),\s*(-?[\d.]+)\s*([\])])", str(label)):
                lo, hi = float(m[1]), float(m[2])
                closed = "right" if m[3] == "]" else "left"
            elif (number := _float(label)) is not None and _float(b["pos"]) is not None \
                    and abs(number - b["pos"]) > 1e-6:
                lo, hi, closed = number, number, "exact"
        if lo is None or hi is None:
            raise Mismatch("WRONG_FIELD", f"bars at {label!r} are not a numeric axis")
        out.append((lo, hi, b["value"], closed))
    return out


def _counts_match(values: np.ndarray, bins: list[tuple]) -> bool:
    n = len(values)
    bins = sorted(bins)
    heights = np.array([h for *_, h, _ in bins], dtype=float)
    top = max(hi for _, hi, _, _ in bins)
    eps = 1e-9
    counts, covered = [], np.zeros(n, dtype=bool)
    for lo, hi, _, closed in bins:
        if closed == "exact":
            inside = np.abs(values - lo) < 1e-6
        elif closed == "right":
            inside = (values > lo + eps) & (values <= hi + eps)
        else:
            last = hi >= top - eps
            inside = (values >= lo - eps) & (values <= hi + eps if last else values < hi - eps)
        counts.append(inside.sum())
        covered |= inside
    counts = np.array(counts, dtype=float)
    widths = np.array([hi - lo for lo, hi, _, _ in bins])
    scaled = [counts, counts / n, 100 * counts / n]
    if (widths > 0).all():
        scaled.append(counts / n / widths)
    if covered.mean() < 0.999:
        return False
    # a value on an edge may fall either side, by floating point
    return any(np.abs(heights - c).max() <= max(2e-3 * np.abs(c).max(), 1e-6)
               or (c is counts and np.abs(heights - c).sum() <= 0.004 * n)
               for c in scaled)


def _hist_panel(g, panel, frame, kinds, reached) -> None:
    recorded = kinds.get("hist", [])
    bars = kinds.get("bar", [])
    groups = {None: frame["x"].dropna().to_numpy(float)}
    if "color" in frame:
        groups = {str(k): v["x"].dropna().to_numpy(float)
                  for k, v in frame.groupby("color")}
    names = _names(groups) if "color" in frame else {}
    maxbins = g.check.get("encoding.x.bin.maxbins")
    if recorded:
        # a density curve over the bars is decoration
        _only(kinds, {"hist"}, {"line", "bar", "fill"})
        reached[0] = 2
        if len(recorded) != len(groups):
            raise Mismatch("WRONG_SERIES", f"{len(recorded)} histograms, "
                                           f"{len(groups)} expected")
        free = dict(groups)
        for h in recorded:
            found = next((k for k, v in free.items() if _same_values(h["values"], v)), "?")
            if found == "?":
                raise Mismatch("WRONG_VALUES", f"the histogram of {len(h['values'])} "
                                               f"values is not of the rows asked for")
            said = _series_name(h["label"], h["color"], panel, names)
            if said is not None and said != found:
                raise Mismatch("WRONG_FIELD", f"labelled {said!r}, is {found!r}")
            free.pop(found)
            if maxbins and h["bins"] != maxbins:
                raise Mismatch("WRONG_STYLE", f"{h['bins']} bins, {maxbins} asked for")
        return
    if not bars:
        raise Mismatch("WRONG_VIZ_TYPE", f"not a histogram: drew {sorted(kinds)}")
    _only(kinds, {"bar"}, {"line", "fill"})
    reached[0] = 2
    series: dict = {}
    for bar in bars:
        name = _series_name(bar["label"], bar["color"], panel, names)
        series.setdefault(name if name is not None else
                          (bar["group"], bar["color"]) if names else None, []).append(bar)
    if len(series) != len(groups):
        raise Mismatch("WRONG_SERIES", f"{len(series)} series, {len(groups)} expected")
    free = dict(groups)
    cells = _shared_cells(list(series.values()))
    for n, (name, members) in enumerate(series.items()):
        bins = _bins_from_bars(members, _is_horizontal(members), panel)
        options = [name] if isinstance(name, str) and name in free else list(free)
        found = next((k for k in options if _counts_match(free[k], bins)), "?")
        if found == "?" and cells:
            found = next((k for k in options if _counts_match(free[k], cells[n])), "?")
        if found == "?":
            raise Mismatch("WRONG_VALUES", "bar heights are not the counts of the data")
        free.pop(found)
        if maxbins and len(members) != maxbins:
            raise Mismatch("WRONG_STYLE", f"{len(members)} bins, {maxbins} asked for")


def _category_label(panel: dict, horizontal: bool, pos: float) -> str | None:
    ticks = panel["y" if horizontal else "x"]["ticks"]
    near = [(abs(k - pos), v) for k, v in ticks if abs(k - pos) <= 0.5]
    return min(near)[1] if near else None


def _spread_groups(g: Gold, frame: pd.DataFrame) -> dict[str | None, np.ndarray]:
    if "x" not in frame:
        return {None: frame["y"].dropna().to_numpy(float)}
    return {str(k): v["y"].dropna().to_numpy(float)
            for k, v in frame.groupby("x", sort=False)}


def _boxes(g, panel, frame, kinds, reached) -> None:
    if "box" not in kinds:
        if _violin_gold(g) and "fill" in kinds:
            return _violins(g, panel, frame, kinds, reached)
        raise Mismatch("WRONG_VIZ_TYPE", f"no boxes: drew {sorted(kinds)}")
    # a strip of the raw points over the boxes is decoration
    _only(kinds, {"box"}, {"points", "scatterline", "line"})
    reached[0] = 2
    groups = _spread_groups(g, frame)
    names = _names(k for k in groups if k is not None)
    if len(kinds["box"]) != len(groups):
        raise Mismatch("WRONG_SERIES", f"{len(kinds['box'])} boxes, "
                                       f"{len(groups)} expected")
    free = dict(groups)
    for box in kinds["box"]:
        label = _category_label(panel, box["horizontal"], box["pos"])
        key = None if None in groups else _category(str(label), names)
        if key not in free:
            raise Mismatch("WRONG_FIELD", f"a box labelled {label!r}")
        want = np.percentile(free.pop(key), [25, 50, 75])
        drawn = [box["q1"], box["med"], box["q3"]]
        if not any(_close(np.multiply(drawn, f), want) for f in _factors(panel)):
            raise Mismatch("WRONG_VALUES", f"{label}: quartiles {drawn}, "
                                           f"expected {want.tolist()}")


def _violin_gold(g: Gold) -> bool:
    return g.viz == "violin"


def _violins(g, panel, frame, kinds, reached) -> None:
    fills = kinds.get("fill", [])
    if not fills:
        raise Mismatch("WRONG_VIZ_TYPE", f"no violins: drew {sorted(kinds)}")
    _only(kinds, {"fill"}, {"line", "points", "scatterline"})
    reached[0] = 2
    groups = _spread_groups(g, frame)
    names = _names(k for k in groups if k is not None)
    if len(fills) != len(groups):
        raise Mismatch("WRONG_SERIES", f"{len(fills)} violins, {len(groups)} expected")
    free = dict(groups)
    for fill in fills:
        v = np.array([[_float(a), _float(b)] for a, b in fill["verts"]], dtype=float)
        # the category axis is the one whose ticks name the groups
        horizontal = any(_category(str(t), names) for _, t in panel["y"]["ticks"])
        value, across = (v[:, 0], v[:, 1]) if horizontal else (v[:, 1], v[:, 0])
        label = _category_label(panel, horizontal, (across.min() + across.max()) / 2)
        key = None if None in groups else _category(str(label), names)
        if key not in free:
            raise Mismatch("WRONG_FIELD", f"a violin labelled {label!r}")
        data = free.pop(key)
        tol = 0.01 * (np.ptp(data) or 1)
        # the centre of area of a density outline is the mean of the data
        cross = value[:-1] * across[1:] - value[1:] * across[:-1]
        area = cross.sum()
        centre = ((value[:-1] + value[1:]) * cross).sum() / (3 * area) if area else np.nan
        if (value.min() > data.min() + tol or value.max() < data.max() - tol
                or not abs(centre - data.mean()) <= 0.25 * data.std()):
            raise Mismatch("WRONG_VALUES", f"{label}: the outline is not of its data")


def _heatmap(g, frame, kinds, reached) -> None:
    _only(kinds, {"grid"})
    reached[0] = 2
    want = {(_norm(x), _norm(y)): float(v) for x, y, v in
            zip(frame["x"], frame["y"], frame["color"])}
    grid = kinds["grid"][0]
    drawn = {}
    for j, row in enumerate(grid["values"]):
        for i, v in enumerate(row):
            if v is not None:
                drawn[(_norm(grid["x"][i]), _norm(grid["y"][j]))] = v
    for cells in (drawn, {(y, x): v for (x, y), v in drawn.items()}):
        if set(cells) == set(want) and _close([cells[k] for k in want], list(want.values())):
            return
    raise Mismatch("WRONG_VALUES", "the cells are not the aggregate asked for")


# -- several panels -------------------------------------------------------------

def _facets(g, shown, reached) -> None:
    names = _names(pd.unique(g.frame["facet"]))
    if len(shown) != len(names):
        raise Mismatch("WRONG_PANELS", f"{len(shown)} charts, one per facet value "
                                       f"({len(names)}) expected")
    seen = set()
    for panel in shown:
        said = " ".join([panel["title"], panel["y"]["label"],
                         *[e["label"] for e in panel["legend"]]])
        found = _category(panel["title"], names) or _category(said, names)
        if found is None or found in seen:
            raise Mismatch("WRONG_PANELS", f"a chart titled {panel['title']!r} does not "
                                           f"say which group it is")
        seen.add(found)
        # pandas keeps a legend with the facet's name on each chart
        panel = {**panel, "legend": [] if g.split is None else panel["legend"]}
        sub = g.frame[g.frame["facet"].astype(str) == found]
        _panel(g, panel, sub, reached)


def _layers(g, shown) -> None:
    hosts = [p for p in shown if p["twins"]]
    if len(shown) != 2 or len(hosts) != 2:
        raise Mismatch("WRONG_PANELS", "two series on two separate y axes were asked for")
    base = g.frame[g.frame["layer"] == 0]
    layer = g.frame[g.frame["layer"] == 1]
    types = [g.viz] + [getattr(la.viz_type, "value", la.viz_type) for la in g.spec.layers]
    error = None
    for order in itertools.permutations(shown):
        try:
            for panel, part, viz in zip(order, (base, layer), types):
                single = Gold(g.spec.model_copy(update={"layers": None}), part, viz,
                              g.unit, {}, g.request)
                _panel(single, panel, part, [0])
            return
        except Mismatch as exc:
            error = exc
    raise error


def _checks(g: Gold, shown: list[dict]) -> None:
    """What the request said that the data cannot show."""
    for path, expected in g.check.items():
        if path == "style.title":
            titles = [t for p in shown for t in (p["title"], p["suptitle"])]
            if _norm(expected) not in map(_norm, titles):
                raise Mismatch("WRONG_STYLE", f"title {expected!r} asked, got "
                                              f"{[t for t in titles if t][:2]}")
        elif path == "style.y_label":
            labels = [t for p in shown for t in (p["y"]["label"], p["supy"])]
            if not any(_norm(expected) in _norm(t) for t in labels):
                raise Mismatch("WRONG_STYLE", f"y label {expected!r} asked, got {labels}")
        elif path in ("encoding.x.scale", "encoding.y.scale"):
            axis = path.split(".")[1]
            if not all(p[axis]["scale"] in (expected, "symlog") for p in shown):
                raise Mismatch("WRONG_STYLE", f"{axis} axis is not on a {expected} scale")
        elif path == "encoding.facet.columns":
            columns = {p["gridcols"] for p in shown}
            if columns != {expected}:
                raise Mismatch("WRONG_STYLE", f"{expected} charts per row asked, got "
                                              f"{sorted(map(str, columns))}")
        elif path != "encoding.x.bin.maxbins":       # checked against the bars
            raise Mismatch("UNSCORABLE", f"no reading for the check {path!r}")
