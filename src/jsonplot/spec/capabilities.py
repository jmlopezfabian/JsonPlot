"""Which channels each chart type accepts.

Declared in one place because it feeds validation, error messages, and the
documentation alike. Adding a viz_type starts with adding a row here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

QUANT = ("quantitative",)
CATEG = ("nominal", "ordinal")
DISCRETE = ("nominal", "ordinal", "temporal")
ANY = ("quantitative", "nominal", "ordinal", "temporal")


@dataclass(frozen=True)
class Capability:
    required: tuple[str, ...]
    optional: tuple[str, ...] = ()
    #: Types accepted per channel; unlisted channels accept anything.
    accepts: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: When True, repeated rows on the discrete axis require an `aggregate`.
    aggregates: bool = False
    #: The role whose value gets aggregated (the measure).
    measure: str | None = None
    description: str = ""
    #: Which presentation options change what this type draws. An option a type
    #: cannot honour is rejected rather than ignored.
    stacks: bool = False
    orients: bool = False
    annotates: bool = False
    #: The axis places its categories side by side, at 0, 1, 2…: there is
    #: nothing to scale, crop or draw a line at. Both True means a grid of cells.
    positional_x: bool = False
    positional_y: bool = False
    #: Marks are drawn from zero, so the measure axis has to include it.
    from_zero: bool = False

    @property
    def channels(self) -> tuple[str, ...]:
        return self.required + self.optional

    def accepts_type(self, role: str, channel_type: str) -> bool:
        allowed = self.accepts.get(role)
        return allowed is None or channel_type in allowed


CAPABILITIES: dict[str, Capability] = {
    "bar": Capability(
        stacks=True, orients=True, annotates=True,
        positional_x=True, from_zero=True,
        required=("x", "y"),
        optional=("color", "facet"),
        accepts={"x": DISCRETE + QUANT, "y": QUANT, "color": DISCRETE, "facet": DISCRETE},
        aggregates=True,
        measure="y",
        description="Grouped or stacked bars over a discrete axis.",
    ),
    "line": Capability(
        annotates=True,
        required=("x", "y"),
        optional=("color", "style", "facet"),
        accepts={"y": QUANT, "color": DISCRETE, "style": DISCRETE, "facet": DISCRETE},
        aggregates=True,
        measure="y",
        description="A continuous series; one line per color category.",
    ),
    "area": Capability(
        stacks=True, annotates=True, from_zero=True,
        required=("x", "y"),
        optional=("color", "facet"),
        accepts={"y": QUANT, "color": DISCRETE, "facet": DISCRETE},
        aggregates=True,
        measure="y",
        description="Like line, filled below the curve; supports stacking.",
    ),
    "scatter": Capability(
        required=("x", "y"),
        optional=("color", "size", "style", "facet"),
        accepts={"x": QUANT + ("temporal",), "y": QUANT, "size": QUANT,
                 "color": ANY, "style": DISCRETE, "facet": DISCRETE},
        description="One mark per row; no implicit aggregation.",
    ),
    "hist": Capability(
        stacks=True, from_zero=True,
        required=("x",),
        optional=("color", "facet"),
        accepts={"x": QUANT + ("temporal",), "color": DISCRETE, "facet": DISCRETE},
        description="Distribution of a quantitative field.",
    ),
    "box": Capability(
        orients=True, positional_x=True,
        required=("y",),
        optional=("x", "color", "facet"),
        accepts={"x": CATEG, "y": QUANT, "color": DISCRETE, "facet": DISCRETE},
        description="Five-number summary per category.",
    ),
    "violin": Capability(
        orients=True, positional_x=True,
        required=("y",),
        optional=("x", "color", "facet"),
        accepts={"x": CATEG, "y": QUANT, "color": DISCRETE, "facet": DISCRETE},
        description="Density per category. Requires the seaborn backend.",
    ),
    "heatmap": Capability(
        required=("x", "y", "color"),
        optional=("facet",),
        accepts={"x": DISCRETE + QUANT, "y": DISCRETE + QUANT, "color": QUANT,
                 "facet": DISCRETE},
        aggregates=True,
        measure="color",
        annotates=True, positional_x=True, positional_y=True,
        description="A grid of x by y cells, shaded by the value in `color`.",
    ),
}

#: Chart types `layers` can be drawn over, and the ones a layer can be.
LAYER_BASES = ("bar", "line", "area")
LAYER_TYPES = ("bar", "line", "area", "scatter")

#: Aggregations whose parts add up to the whole, so stacking them means
#: something. A stack of means is as tall as nothing in the data.
ADDITIVE = frozenset({"sum", "count"})

#: Aggregations that only make sense over numbers.
NUMERIC_ONLY = frozenset({"sum", "mean", "median", "std"})
