"""Renderer registry.

Adding a chart type means describing what it accepts (a `Capability`), writing a
class and decorating it. An external package can do that without touching the
core: the contract's vocabulary, the JSON Schema and the briefing are all read
from `CAPABILITIES` when they are asked for.
"""

from __future__ import annotations

from dataclasses import replace

from ..binding.errors import Code, SpecError
from ..spec import dialects
from ..spec.capabilities import CAPABILITIES, Capability
from ..spec.models import CHANNELS
from .base import Renderer

_REGISTRY: dict[tuple[str, str], Renderer] = {}
#: The renderers this package ships, so that undoing an override restores them.
_BUILTIN: dict[tuple[str, str], Renderer] = {}
_BUILTIN_TYPES = frozenset(CAPABILITIES)


def register(viz_type: str, backend: str, *, capability: Capability | None = None):
    """Class decorator: draw `viz_type` on `backend` with this renderer.

    A type that does not exist yet needs `capability=`, which says what its
    contracts may contain; without it nothing could validate them, so that is
    an error here rather than at the first contract. A second backend for the
    same type needs no capability.
    """
    known = CAPABILITIES.get(viz_type)
    if known is None:
        _check_new_type(viz_type, capability)
    elif capability is not None and capability != known:
        raise ValueError(
            f"'{viz_type}' already has a different capability; unregister it "
            f"first, or pick another name")

    def decorator(cls: type[Renderer]) -> type[Renderer]:
        if viz_type not in CAPABILITIES:
            if capability is None:
                raise ValueError(f"'{viz_type}' is no longer registered")
            CAPABILITIES[viz_type] = replace(capability)  # a row of its own
        cls.viz_type = viz_type
        cls.backend = backend
        _REGISTRY[(viz_type, backend)] = cls()
        if cls.__module__.startswith(f"{__package__}."):
            _BUILTIN[(viz_type, backend)] = _REGISTRY[(viz_type, backend)]
        return cls
    return decorator


def _check_new_type(viz_type: str, capability: Capability | None) -> None:
    if capability is None:
        raise ValueError(
            f"'{viz_type}' is a new chart type: pass capability=Capability(...) "
            f"so that contracts for it can be validated")
    if not viz_type or viz_type != viz_type.strip().lower():
        raise ValueError(f"viz_type must be a lowercase name, not {viz_type!r}")
    if viz_type in dialects._VIZ_VALUES:
        raise ValueError(f"'{viz_type}' is already a synonym of "
                         f"'{dialects._VIZ_VALUES[viz_type]}'")
    unknown = set(capability.channels) | set(capability.accepts)
    unknown -= set(CHANNELS)
    if unknown:
        raise ValueError(f"unknown channel(s) {sorted(unknown)}; "
                         f"channels are {list(CHANNELS)}")
    if capability.aggregates and capability.measure not in capability.required:
        raise ValueError("a type that aggregates needs 'measure' naming one of "
                         "its required channels")


def unregister(viz_type: str, backend: str | None = None) -> None:
    """Undo `register`: drop the renderer on `backend`, or on every backend.

    A built-in renderer that had been overridden comes back, and a type that
    ends up with no renderer leaves the vocabulary (built-in types stay).
    """
    for key in [k for k in _REGISTRY
                if k[0] == viz_type and backend in (None, k[1])]:
        if key in _BUILTIN:
            _REGISTRY[key] = _BUILTIN[key]
        else:
            del _REGISTRY[key]
    if viz_type not in _BUILTIN_TYPES and not any(v == viz_type for v, _ in _REGISTRY):
        CAPABILITIES.pop(viz_type, None)


def get_renderer(viz_type: str, backend: str) -> tuple[Renderer | None, SpecError | None]:
    hit = _REGISTRY.get((viz_type, backend))
    if hit is not None:
        return hit, None
    others = sorted(b for (v, b) in _REGISTRY if v == viz_type)
    return None, SpecError(
        Code.RENDERER_NOT_FOUND, "viz_type",
        f"the '{backend}' backend does not draw '{viz_type}'",
        hint=(f"backends available for '{viz_type}': {', '.join(others)}" if others
              else f"available types: {', '.join(sorted({v for v, _ in _REGISTRY}))}"),
    )


def available() -> dict[str, list[str]]:
    """{viz_type: [backends]} — what this installation can draw."""
    out: dict[str, list[str]] = {}
    for viz, backend in sorted(_REGISTRY):
        out.setdefault(viz, []).append(backend)
    return out
