"""jsonplot as an MCP server, so any agent can chart local data files.

    jsonplot-mcp --root ~/data

It speaks the Model Context Protocol over stdio and offers five read-only
tools: `list_data`, `describe_data`, `get_contract`, `validate_chart` and
`render_chart`. The contract, the pipeline and the structured errors are the
library's own; what this module adds is the boundary around them, because here
both the file paths and the contract are written by a model:

* data is read only from inside the allowed roots, symlinks resolved first;
* only local CSV, Parquet and JSON files under a size limit are opened, and
  nothing that looks like a URL ever reaches pandas;
* nothing is written: a contract with `output.path` is refused;
* the image is capped in pixels, whatever `figsize` and `dpi` ask for.

This module is named `jsonplot.mcp` and imports the SDK's `mcp` package with
absolute imports, so the two do not collide.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
import stat
import struct
import sys
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any

try:
    from mcp.server import MCPServer
    from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
except ImportError as exc:  # pragma: no cover - depends on the install
    # ImportError, not only ModuleNotFoundError: an mcp 1.x has no MCPServer
    raise ModuleNotFoundError(
        "jsonplot.mcp needs the MCP SDK (2.1 or later): pip install 'jsonplot[mcp]'"
    ) from exc

import matplotlib
import pandas as pd

from . import api
from .binding.errors import SpecError, SpecErrorGroup, close_matches
from .cli import _read_data
from .render.driver import close, render
from .spec import briefing
from .spec.models import Spec
from .spec.parse import canonical_dict, parse_spec, salvage
from .transform.pipeline import build_plot_frame

__all__ = ["create_server", "main"]

#: What the loader can read. It would treat any other suffix as CSV.
EXTENSIONS = (".csv", ".json", ".ndjson", ".parquet", ".pq")
DEFAULT_MAX_FILE_MB = 100.0

#: Limits of one rendered image.
MAX_SIDE_PX = 2000
MAX_PIXELS = 4_000_000
MAX_FIGSIZE_IN = 30.0
MIN_FIGSIZE_IN = 1.0
#: Below this, text cannot be rasterized; a figure that needs less is refused.
MIN_DPI = 10

#: Rows times columns a Parquet file may declare; it can be far bigger unpacked
#: than it is on disk.
MAX_PARQUET_CELLS = 20_000_000

_MAX_LISTED = 200
_MAX_SCANNED = 20_000
_MAX_COLUMNS = 200
_MAX_TEXT = 200
_SKIPPED_DIRS = {"node_modules", "__pycache__", "venv"}
_URL = re.compile(r"^\s*([a-z][a-z0-9+.-]*://|file:|data:)", re.IGNORECASE)

_READ_ONLY = ToolAnnotations(
    read_only_hint=True, destructive_hint=False,
    idempotent_hint=True, open_world_hint=False,
)

_INSTRUCTIONS = """\
Draws charts from local CSV, Parquet and JSON files. You write a jsonplot
contract (a JSON object naming which column goes in which visual channel), not
plotting code. Workflow: list_data -> describe_data -> get_contract (once per
session) -> render_chart. If render_chart or validate_chart return errors, fix
the contract using each error's `path`, `hint` and `did_you_mean`, and retry."""


class _Refused(Exception):
    """A request the server will not serve, as one structured error."""

    def __init__(self, code: str, message: str, hint: str | None = None,
                 path: str = "path", did_you_mean: list[str] | None = None):
        super().__init__(message)
        self.error = SpecError(code, path, message, hint=hint,
                               did_you_mean=did_you_mean or [])


class _Files:
    """Every file system access the server makes on a caller's behalf."""

    def __init__(self, roots: Iterable[str | os.PathLike], max_bytes: int):
        self.roots: list[Path] = []
        for root in roots:
            if not str(root).strip():
                # Path("") is the working directory, which an unset variable in
                # a client's configuration would otherwise open
                raise ValueError("a root cannot be empty")
            resolved = Path(root).expanduser().resolve()
            if not resolved.is_dir():
                raise ValueError(f"root is not a directory: {root}")
            self.roots.append(resolved)
        if not self.roots:
            raise ValueError("at least one root is needed")
        self.max_bytes = max_bytes

    def resolve(self, raw: str, *, directory: bool = False) -> Path:
        """A caller's path -> a real path inside a root, or `_Refused`.

        Containment is checked on the fully resolved path, and before anything
        is asked about the file, so that a refusal says nothing about what
        exists outside the roots. Messages quote only what the caller sent,
        never where a symlink led.
        """
        if not raw or "\0" in raw:
            raise _Refused("INVALID_PATH", "the path is empty or malformed")
        if _URL.match(raw) or raw.startswith("\\\\"):
            raise _Refused("REMOTE_PATH_REFUSED", "only local files can be read",
                           hint="download the file into an allowed directory first")
        try:
            given = Path(raw).expanduser()
            bases = [given] if given.is_absolute() else [r / given for r in self.roots]
            candidates = [b.resolve() for b in bases]
        except (OSError, RuntimeError, ValueError):
            raise _Refused("INVALID_PATH", f"cannot resolve {raw!r}") from None

        inside = [(c, root) for c in candidates if (root := self._root_of(c))]
        if not inside:
            raise _Refused("PATH_OUTSIDE_ROOT", f"{raw!r} is outside the allowed directories",
                           hint=self._allowed_hint())
        try:
            path, root = next((p for p in inside if p[0].exists()), inside[0])
        except OSError:  # a name longer than the file system takes
            raise _Refused("INVALID_PATH", "the path cannot be looked up") from None

        if _hidden(path, root):
            raise _Refused("HIDDEN_PATH", "hidden files and directories are not read")
        if directory:
            if not path.is_dir():
                raise _Refused("FILE_NOT_FOUND", f"no such directory: {raw!r}")
            return path

        if path.suffix.lower() not in EXTENSIONS:
            raise _Refused("UNSUPPORTED_FILE_TYPE", f"not a supported data file: {raw!r}",
                           hint="supported: " + ", ".join(EXTENSIONS))
        try:
            info = path.stat()
        except FileNotFoundError:
            raise _Refused("FILE_NOT_FOUND", f"no such file: {raw!r}",
                           hint="use list_data to see what is available",
                           did_you_mean=self._similar(path, given)) from None
        except OSError:
            raise _Refused("DATA_UNREADABLE", f"cannot access {raw!r}") from None
        if not stat.S_ISREG(info.st_mode):
            raise _Refused("NOT_A_FILE", f"not a regular file: {raw!r}")
        if info.st_size > self.max_bytes:
            raise _Refused(
                "FILE_TOO_LARGE",
                f"{raw!r} is {info.st_size} bytes; the limit is {self.max_bytes}",
                hint="use a sample or an aggregate of it, or ask the user to "
                     "raise --max-file-mb")
        return path

    def load(self, raw: str) -> pd.DataFrame:
        path = self.resolve(raw)
        try:
            if path.suffix.lower() in (".parquet", ".pq"):
                _check_parquet_size(path)
            return _read_data(str(path))
        except _Refused:
            raise
        except ImportError:
            raise _Refused("MISSING_DEPENDENCY",
                           "reading this file needs an engine that is not installed",
                           hint="for Parquet: pip install pyarrow") from None
        except Exception as exc:
            # the parser's own message can quote the file, so only its type goes out
            raise _Refused("DATA_UNREADABLE",
                           f"cannot read {raw!r} ({type(exc).__name__})",
                           hint="check that the content matches the extension "
                                "and is UTF-8") from None

    def listing(self, directory: str | None) -> dict:
        tops = [self.resolve(directory, directory=True)] if directory else self.roots
        files: list[dict] = []
        seen: set[Path] = set()
        scanned = 0
        truncated = False
        for top in tops:
            for here, dirs, names in os.walk(top, followlinks=False):
                dirs[:] = sorted(d for d in dirs
                                 if not d.startswith(".") and d not in _SKIPPED_DIRS)
                scanned += len(dirs) + len(names)
                for name in sorted(names):
                    if name.startswith(".") or Path(name).suffix.lower() not in EXTENSIONS:
                        continue
                    entry = Path(here) / name
                    try:  # only what `resolve` would accept: a symlink counts
                        # as the file it leads to
                        real = entry.resolve()
                        root = self._root_of(real)
                        if (root is None or _hidden(real, root) or entry in seen
                                or real.suffix.lower() not in EXTENSIONS
                                or not real.is_file()):
                            continue
                        size = real.stat().st_size
                    except (OSError, RuntimeError):
                        continue
                    if len(files) >= _MAX_LISTED:
                        truncated = True
                        break
                    seen.add(entry)
                    item = {"path": str(entry), "size_bytes": size}
                    if size > self.max_bytes:
                        item["too_large"] = True
                    files.append(item)
                if truncated or scanned >= _MAX_SCANNED:
                    truncated = True
                    break
        out: dict = {"roots": [str(r) for r in self.roots], "files": files}
        if truncated:
            out["truncated"] = "not everything is listed; pass a narrower 'directory'"
        return out

    def _root_of(self, path: Path) -> Path | None:
        """The innermost root holding `path`: allowing a hidden directory inside
        another root is a decision about that directory."""
        holding = [r for r in self.roots if path.is_relative_to(r)]
        return max(holding, key=lambda r: len(r.parts), default=None)

    def _allowed_hint(self) -> str:
        return "allowed directories: " + ", ".join(str(r) for r in self.roots)

    def _similar(self, path: Path, given: Path) -> list[str]:
        """Files of the same folder, spelled the way the caller spelled it."""
        try:
            names = [p.name for p in path.parent.iterdir()
                     if p.suffix.lower() in EXTENSIONS and not p.name.startswith(".")]
        except OSError:
            return []
        return [str(given.parent / name)
                for name in close_matches(path.name, names[:_MAX_SCANNED])]


def _hidden(path: Path, root: Path) -> bool:
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def _check_parquet_size(path: Path) -> None:
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return  # pandas may have another engine, or will say what is missing
    meta = pq.read_metadata(path)
    if meta.num_rows * meta.num_columns > MAX_PARQUET_CELLS:
        raise _Refused("FILE_TOO_LARGE",
                       f"the file declares {meta.num_rows} rows by {meta.num_columns} "
                       f"columns; the limit is {MAX_PARQUET_CELLS} values",
                       hint="use a sample or an aggregate of it")


# --------------------------------------------------------------------------
# Contract and image
# --------------------------------------------------------------------------


def _parse(contract: Any) -> tuple[Spec | None, list[SpecError]]:
    """`parse_spec`, plus the one thing valid contracts may not do here."""
    spec, errors = parse_spec(contract)
    return spec, errors + _output_path(spec)


def _output_path(spec: Spec | None) -> list[SpecError]:
    if spec is None or spec.output.path is None:
        return []
    return [SpecError(
        "OUTPUT_PATH_NOT_ALLOWED", "output.path",
        "this server does not write files",
        hint="remove 'output.path'; the image is returned in the response")]


def _validate(contract: Any, df: pd.DataFrame) -> list[SpecError]:
    spec, errors = _parse(contract)
    if spec is None:
        # what can still be read of it is checked too
        canonical = canonical_dict(contract)
        rest = salvage(canonical) if canonical is not None else None
        return api.validate(contract, df) + _output_path(rest)
    return errors + api.validate(spec, df)


def _clamp_dpi(dpi: float, width: float, height: float) -> float:
    return min(dpi, MAX_SIDE_PX / max(width, height),
               math.sqrt(MAX_PIXELS / (width * height)))


def _inches(value: float, default: float) -> float:
    if not math.isfinite(value):
        return default
    return min(max(value, MIN_FIGSIZE_IN), MAX_FIGSIZE_IN)


def _png(spec: Spec, df: pd.DataFrame) -> bytes:
    """Draw a parsed contract into PNG bytes no larger than the pixel limits.

    The limit is applied twice: to the figure asked for, before anything is
    allocated, and to the figure drawn, which facets and outside legends make
    bigger than `figsize`.
    """
    w, h = spec.style.figsize
    w, h = _inches(w, 10.0), _inches(h, 6.0)
    dpi = max(1, int(_clamp_dpi(spec.output.dpi, w, h)))
    spec = spec.model_copy(update={
        "style": spec.style.model_copy(update={"figsize": (w, h)}),
        "output": spec.output.model_copy(update={"dpi": dpi, "path": None}),
    })
    bound = api.resolve(spec, df)
    # titles and labels come from a model: never hand them to a LaTeX process
    with matplotlib.rc_context({"text.usetex": False}):
        fig = render(bound, build_plot_frame(bound))
        try:
            box = fig.get_tightbbox()  # inches; bbox_inches="tight" adds a margin
            dpi = _clamp_dpi(dpi, box.width + 0.25, box.height + 0.25)
            if dpi < MIN_DPI:
                raise _Refused(
                    "IMAGE_TOO_LARGE", "the drawn figure does not fit in the pixel limit",
                    hint="shorten titles and labels, or use fewer facets or more "
                         "facet columns", path="style")
            fig.set_dpi(dpi)
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                        transparent=spec.output.transparent)
            return buf.getvalue()
        finally:
            close(fig)


def _shorten(value: Any) -> Any:
    if isinstance(value, str) and len(value) > _MAX_TEXT:
        return value[:_MAX_TEXT] + "…"
    return value


def _describe(df: pd.DataFrame) -> dict:
    shown = df.iloc[:, :_MAX_COLUMNS]
    out = api.describe_dataframe(shown)
    for info in out["columns"].values():
        if "examples" in info:
            info["examples"] = [_shorten(v) for v in info["examples"]]
    if df.shape[1] > _MAX_COLUMNS:
        out["columns_omitted"] = df.shape[1] - _MAX_COLUMNS
    return out


# --------------------------------------------------------------------------
# Server
# --------------------------------------------------------------------------


def _strict(value: Any) -> Any:
    """JSON has no infinity: such numbers go out as text."""
    if isinstance(value, dict):
        return {k: _strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict(v) for v in value]
    return str(value) if isinstance(value, float) and not math.isfinite(value) else value


def _text(payload: Any) -> TextContent:
    if not isinstance(payload, str):
        payload = json.dumps(_strict(payload), ensure_ascii=False, indent=2,
                             default=str, allow_nan=False)
    return TextContent(type="text", text=payload)


def _result(*content, is_error: bool = False) -> CallToolResult:
    # no structured_content: some clients then show it instead of `content`,
    # and the image would never reach the model
    return CallToolResult(content=list(content), is_error=is_error)


def _failure(errors: list[SpecError]) -> CallToolResult:
    return _result(_text({"ok": False, "errors": [e.to_dict() for e in errors]}),
                   is_error=True)


def create_server(
    roots: Iterable[str | os.PathLike] | None = None,
    *,
    max_file_bytes: int = int(DEFAULT_MAX_FILE_MB * 1024 * 1024),
) -> MCPServer:
    """The server, not yet running. `roots` defaults to the working directory."""
    files = _Files([Path.cwd()] if roots is None else roots, max_file_bytes)
    # the SDK runs these tools on worker threads; matplotlib's rcParams and
    # pyplot's registry are global, and one load at a time also bounds memory
    lock = threading.Lock()

    from . import __version__

    server = MCPServer("jsonplot", instructions=_INSTRUCTIONS,
                       version=__version__, log_level="WARNING")

    def guarded(work) -> CallToolResult:
        try:
            with lock:
                return work()
        except _Refused as exc:
            return _failure([exc.error])
        except SpecErrorGroup as exc:
            return _failure(exc.errors)
        except Exception as exc:
            return _failure([SpecError(
                "INTERNAL_ERROR", "$", f"{type(exc).__name__}: {_shorten(str(exc))}",
                hint="simplify the contract, or check the column types")])

    def tool(title: str):
        return server.tool(title=title, annotations=_READ_ONLY, structured_output=False)

    @tool("List data files")
    def list_data(directory: str | None = None) -> CallToolResult:
        """List the CSV, Parquet and JSON files this server is allowed to read.

        Returns the allowed root directories and, for each file, its absolute
        path and size. Hidden files are skipped. Pass `directory` (inside a
        root) to look in one folder only, for instance when the listing says it
        was truncated.
        """
        return guarded(lambda: _result(_text(files.listing(directory))))

    @tool("Describe a data file")
    def describe_data(path: str) -> CallToolResult:
        """Summarize a data file: row count and, per column, dtype, inferred
        type (quantitative, nominal, temporal...), distinct and null counts,
        and a range or example values.

        Call this before writing a contract: column names in the contract must
        match these exactly. `path` is a local .csv, .json, .ndjson, .parquet
        or .pq file, absolute or relative to an allowed root. ISO 8601 date
        columns are read as temporal.
        """
        return guarded(lambda: _result(_text(_describe(files.load(path)))))

    @tool("Get the chart contract reference")
    def get_contract(path: str | None = None) -> CallToolResult:
        """Return the reference for writing a chart contract: chart types,
        channels, data operations, style options, rules and an example.

        With `path`, it also describes that file's columns. Read it once before
        the first `render_chart`.
        """
        def work() -> CallToolResult:
            df = files.load(path) if path else None
            doc = briefing.contract(df if df is None else df.iloc[:, :_MAX_COLUMNS])
            if df is not None and df.shape[1] > _MAX_COLUMNS:
                doc += (f"\n\nThe file has {df.shape[1] - _MAX_COLUMNS} more columns, "
                        "not described here.")
            return _result(_text(
                doc + "\n\n## On this server\n\nDo not set `output.path`: nothing "
                "is written to disk, and `render_chart` returns a PNG whatever "
                "`output.format` says.\n"))

        return guarded(work)

    @tool("Validate a chart contract")
    def validate_chart(contract: dict[str, Any] | str, path: str) -> CallToolResult:
        """Check a chart contract against a data file without drawing it.

        Returns `{"valid": true}` or `{"valid": false, "errors": [...]}`, each
        error with `code`, `path` (where in the contract), `message` and, when
        known, `hint` and `did_you_mean`. `contract` is a JSON object, `path`
        a data file as in `describe_data`.
        """
        def work() -> CallToolResult:
            errors = _validate(contract, files.load(path))
            return _result(_text({"valid": not errors,
                                  "errors": [e.to_dict() for e in errors]}))

        return guarded(work)

    @tool("Render a chart")
    def render_chart(contract: dict[str, Any] | str, path: str) -> CallToolResult:
        """Draw a chart from a data file and return it as a PNG image.

        `contract` is a JSON object following `get_contract`, for example
        {"viz_type": "bar", "encoding": {"x": "region", "y": {"field":
        "revenue", "aggregate": "sum"}}}. `path` is a data file as in
        `describe_data`. If the contract cannot be drawn, the result is an
        error listing the problems with `code`, `path`, `hint` and
        `did_you_mean`: fix the contract and call again. Nothing is written to
        disk, so leave `output.path` out. Very large `figsize` or `dpi` values
        are scaled down.
        """
        def work() -> CallToolResult:
            df = files.load(path)
            spec, errors = _parse(contract)
            if spec is None or errors:
                # the data errors too, so one round of repair can fix them all
                return _failure(_validate(contract, df))
            data = _png(spec, df)
            width, height = struct.unpack(">II", data[16:24])
            return _result(
                ImageContent(type="image", data=base64.b64encode(data).decode("ascii"),
                             mime_type="image/png"),
                _text(f"{spec.viz_type} chart, {width}x{height} px"))

        return guarded(work)

    return server


def main(argv: list[str] | None = None) -> None:
    """Entry point of `jsonplot-mcp`."""
    parser = argparse.ArgumentParser(
        prog="jsonplot-mcp",
        description="MCP server (stdio) that draws charts from local data files.")
    parser.add_argument(
        "--root", action="append", metavar="DIR",
        help="directory data may be read from; repeatable (default: the current one)")
    parser.add_argument(
        "--max-file-mb", type=float, default=DEFAULT_MAX_FILE_MB, metavar="MB",
        help="largest data file to read (default: %(default)s)")
    args = parser.parse_args(argv)

    if not args.root and Path.cwd() == Path(Path.cwd().anchor):
        # some desktop clients start servers in "/": that would allow everything
        parser.error("started in the filesystem root; pass --root DIR")
    matplotlib.use("Agg")  # headless, and tools run off the main thread
    try:
        server = create_server(args.root,
                               max_file_bytes=int(args.max_file_mb * 1024 * 1024))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    server.run("stdio")


if __name__ == "__main__":
    sys.exit(main())
