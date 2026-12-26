"""The dashboard contract.

As in `jsonplot.spec.models`, these models are the single source of truth:
validation, the JSON Schema and the briefing are all read from them. A chart is
deliberately typed as a plain object here: it is a jsonplot contract in any of
its dialects, and it is validated by the same code that validates one on its
own.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..spec.models import Aggregate, Filter

ControlType = Literal["multiselect", "select", "date_range", "number_range", "search"]
KpiFormat = Literal["number", "compact", "percent"]

#: The keys of an item that say what it is. Exactly one per item.
ITEM_KINDS = ("kpi", "chart", "table", "text")

#: The most distinct values a `multiselect` or `select` offers. Past this a
#: dropdown stops being a way of choosing; use `search`.
MAX_OPTIONS = 200
MAX_COLUMNS = 4
MAX_TABLE_ROWS = 10_000


class _Strict(BaseModel):
    """Unknown keys are reported, never ignored."""

    model_config = ConfigDict(extra="forbid")


class Control(_Strict):
    """A filter the viewer can change. One per column."""

    field: str = Field(min_length=1, description="Column the control filters.")
    type: ControlType
    label: str | None = Field(default=None, description="Defaults to the column name.")
    default: Any = Field(
        default=None,
        description="multiselect: list of values; select: one value; date_range: "
                    "[start, end] ISO dates; number_range: [low, high]; search: text.",
    )


class Kpi(_Strict):
    """One number, computed from the filtered rows."""

    field: str | None = Field(default=None, description="Required unless agg is 'count'.")
    agg: Aggregate = "sum"
    label: str | None = None
    format: KpiFormat = Field(
        default="number", description="'percent' shows 0.25 as 25%.")
    decimals: int | None = Field(default=None, ge=0, le=6)
    prefix: str = ""
    suffix: str = ""
    filters: list[Filter] = Field(
        default_factory=list, description="Applied on top of the controls.")


class Table(_Strict):
    """Rows of the filtered data."""

    title: str | None = None
    columns: list[str] | None = Field(default=None, min_length=1,
                                      description="Defaults to every column.")
    limit: int = Field(default=100, ge=1, le=MAX_TABLE_ROWS)
    sort: str | None = Field(default=None, description="A column; '-column' descends.")


class Item(_Strict):
    """One tile. Exactly one of `kpi`, `chart`, `table` or `text`."""

    kpi: Kpi | None = None
    chart: dict[str, Any] | None = None
    table: Table | None = None
    text: str | None = None
    width: int = Field(default=1, ge=1, strict=True, description="Grid columns this item spans.")
    ignores: list[str] = Field(
        default_factory=list, description="Control fields this item does not follow.")

    @property
    def kind(self) -> str:
        return next(k for k in ITEM_KINDS if getattr(self, k) is not None)


class Dashboard(_Strict):
    """A complete dashboard contract."""

    version: Literal["1.0"] = "1.0"
    title: str | None = None
    description: str | None = None
    controls: list[Control] = Field(default_factory=list)
    columns: int = Field(default=1, ge=1, le=MAX_COLUMNS, strict=True)
    items: list[Item] = Field(min_length=1)
