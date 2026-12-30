"""jsonplot — a JSON contract and a DataFrame go in, a figure comes out."""

from .api import (
    build_frame, describe_dataframe, inspect, plot, resolve, supported, validate,
)
from .dashboard import dashboard_contract, validate_dashboard
from .export import to_vega_lite
from .binding.errors import Code, SpecError, SpecErrorGroup
from .render.base import RenderContext, Renderer
from .render.registry import register, unregister
from .spec.briefing import contract
from .spec.capabilities import Capability
from .spec.models import Spec
from .spec.schema import capability_summary, json_schema, tool_definition

__version__ = "0.3.0"

__all__ = [
    "Capability", "Code", "RenderContext", "Renderer", "Spec", "SpecError",
    "SpecErrorGroup", "build_frame",
    "capability_summary", "contract", "dashboard_contract", "describe_dataframe", "inspect",
    "json_schema",
    "plot", "register", "resolve", "supported", "to_vega_lite",
    "tool_definition", "unregister", "validate", "validate_dashboard",
]
