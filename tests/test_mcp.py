"""The MCP server: what an agent sees, and what it must not be able to reach."""

from __future__ import annotations

import base64
import json
import os
import struct
import subprocess
import sys

import pytest

pytest.importorskip("mcp", reason="needs the 'mcp' extra")

import anyio  # noqa: E402
import pandas as pd  # noqa: E402
from mcp.client import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

from jsonplot import _image, cli  # noqa: E402
from jsonplot import mcp as server_module  # noqa: E402
from jsonplot.mcp import create_server  # noqa: E402

BAR = {"viz_type": "bar", "encoding": {
    "x": "region", "y": {"field": "revenue", "aggregate": "sum"}}}
BROKEN = {"viz_type": "bar", "encoding": {
    "x": "regon", "y": {"field": "revenue", "aggregate": "sum"}}}
CSV = "date,region,revenue\n2026-01-01,north,3\n2026-02-01,south,5\n"
SECRET = "hunter2-do-not-leak"


@pytest.fixture
def root(tmp_path):
    inside = tmp_path / "root"
    inside.mkdir()
    (inside / "sales.csv").write_text(CSV)
    (tmp_path / "secret.csv").write_text(f"password\n{SECRET}\n")
    return inside


def call(server, name, **arguments):
    async def run():
        async with Client(server) as client:
            return await client.call_tool(name, arguments)

    return anyio.run(run)


def payload(result) -> dict:
    return json.loads(result.content[0].text)


def codes(result) -> list[str]:
    return [e["code"] for e in payload(result)["errors"]]


def png_size(result) -> tuple[int, int]:
    image = result.content[0]
    assert (image.type, image.mime_type) == ("image", "image/png")
    data = base64.b64decode(image.data)
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    return struct.unpack(">II", data[16:24])


def test_tools_are_listed_as_read_only(root):
    async def run():
        async with Client(create_server([root])) as client:
            return (await client.list_tools()).tools

    tools = {t.name: t for t in anyio.run(run)}
    assert set(tools) == {"list_data", "describe_data", "get_contract",
                          "validate_chart", "render_chart"}
    for tool in tools.values():
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.open_world_hint is False
        assert tool.description


def test_list_describe_and_contract(root):
    server = create_server([root])
    listed = payload(call(server, "list_data"))
    assert [f["path"] for f in listed["files"]] == [str(root.resolve() / "sales.csv")]

    described = payload(call(server, "describe_data", path="sales.csv"))
    assert described["n_rows"] == 2
    assert described["columns"]["date"]["inferred_type"] == "temporal"

    assert "viz_type" in call(server, "get_contract").content[0].text
    assert "revenue" in call(server, "get_contract", path="sales.csv").content[0].text


@pytest.mark.parametrize("name", ["data.json", "data.ndjson", "data.parquet"])
def test_other_formats(root, name):
    df = pd.DataFrame({"region": ["north", "south"], "revenue": [3, 5]})
    if name.endswith("parquet"):
        pytest.importorskip("pyarrow")
        df.to_parquet(root / name)
    else:
        df.to_json(root / name, orient="records", lines=name.endswith("ndjson"))
    result = call(create_server([root]), "render_chart", contract=BAR, path=name)
    assert not result.is_error
    png_size(result)


def test_errors_then_repair(root):
    server = create_server([root])
    failed = call(server, "render_chart", contract=BROKEN, path="sales.csv")
    assert failed.is_error
    error = payload(failed)["errors"][0]
    assert error["code"] == "COLUMN_NOT_FOUND"
    assert error["path"] == "encoding.x.field"
    assert "region" in error["did_you_mean"]

    checked = call(server, "validate_chart", contract=BROKEN, path="sales.csv")
    assert not checked.is_error and payload(checked)["valid"] is False
    assert payload(call(server, "validate_chart", contract=json.dumps(BAR),
                        path="sales.csv")) == {"valid": True, "errors": []}

    fixed = call(server, "render_chart", contract=BAR, path="sales.csv")
    assert not fixed.is_error
    png_size(fixed)
    assert fixed.structured_content is None


@pytest.mark.parametrize("extra", [
    {"output": {"path": "{out}"}},
    {"path": "{out}"},  # the flat dialect
])
@pytest.mark.parametrize("tool", ["render_chart", "validate_chart"])
def test_output_path_is_refused_and_nothing_is_written(root, tmp_path, tool, extra):
    out = tmp_path / "written.png"
    contract = json.loads(json.dumps({**BAR, **extra}).replace("{out}", str(out)))
    result = call(create_server([root]), tool, contract=contract, path="sales.csv")
    assert "OUTPUT_PATH_NOT_ALLOWED" in codes(result)
    assert not out.exists()


@pytest.mark.parametrize(("path", "code"), [
    ("../secret.csv", "PATH_OUTSIDE_ROOT"),
    ("{outside}", "PATH_OUTSIDE_ROOT"),
    ("../does-not-exist.csv", "PATH_OUTSIDE_ROOT"),
    ("link.csv", "PATH_OUTSIDE_ROOT"),
    ("linkdir/secret.csv", "PATH_OUTSIDE_ROOT"),
    ("https://example.com/data.csv", "REMOTE_PATH_REFUSED"),
    ("s3://bucket/data.csv", "REMOTE_PATH_REFUSED"),
    ("file:///etc/passwd", "REMOTE_PATH_REFUSED"),
    (".hidden.csv", "HIDDEN_PATH"),
    ("model.pkl", "UNSUPPORTED_FILE_TYPE"),
    ("sales.csv.gz", "UNSUPPORTED_FILE_TYPE"),
    ("folder.csv", "NOT_A_FILE"),
    ("salez.csv", "FILE_NOT_FOUND"),
    ("a\0.csv", "INVALID_PATH"),
])
@pytest.mark.parametrize("tool", ["describe_data", "render_chart"])
def test_refused_paths(root, tmp_path, tool, path, code):
    (root / "link.csv").symlink_to(tmp_path / "secret.csv")
    (root / "linkdir").symlink_to(tmp_path, target_is_directory=True)
    (root / ".hidden.csv").write_text(CSV)
    (root / "model.pkl").write_bytes(b"\x80\x04N.")
    (root / "folder.csv").mkdir()
    arguments = {"path": path.replace("{outside}", str(tmp_path / "secret.csv"))}
    if tool == "render_chart":
        arguments["contract"] = BAR
    result = call(create_server([root]), tool, **arguments)
    assert result.is_error
    assert codes(result) == [code]
    assert SECRET not in result.content[0].text


def test_listing_stays_inside_the_roots(root, tmp_path):
    (root / "link.csv").symlink_to(tmp_path / "secret.csv")
    (root / "linkdir").symlink_to(tmp_path, target_is_directory=True)
    server = create_server([root])
    listed = payload(call(server, "list_data"))
    assert [f["path"].rsplit(os.sep, 1)[1] for f in listed["files"]] == ["sales.csv"]
    assert codes(call(server, "list_data", directory="..")) == ["PATH_OUTSIDE_ROOT"]


def test_several_roots(root, tmp_path):
    second = tmp_path / "second"
    second.mkdir()
    (second / "other.csv").write_text(CSV)
    server = create_server([root, second])
    assert not call(server, "describe_data", path="other.csv").is_error
    assert len(payload(call(server, "list_data"))["files"]) == 2


def test_oversized_file(root):
    server = create_server([root], max_file_bytes=10)
    assert codes(call(server, "describe_data", path="sales.csv")) == ["FILE_TOO_LARGE"]
    assert payload(call(server, "list_data"))["files"][0]["too_large"] is True


def test_parse_failure_does_not_quote_the_file(root):
    (root / "bad.json").write_text('{"token": ' + SECRET)
    result = call(create_server([root]), "describe_data", path="bad.json")
    assert codes(result) == ["DATA_UNREADABLE"]
    assert SECRET not in result.content[0].text


@pytest.mark.parametrize("style", [
    {"figsize": [1000, 1000]},
    {"figsize": [1000, 1]},
    {"figsize": [-5, 0]},
    {"title": "long title " * 20},
])
def test_image_size_is_capped(root, style):
    contract = {**BAR, "style": style, "output": {"dpi": 600}}
    result = call(create_server([root]), "render_chart", contract=contract,
                  path="sales.csv")
    assert not result.is_error
    width, height = png_size(result)
    assert max(width, height) <= _image.MAX_SIDE_PX + 2
    assert width * height <= _image.MAX_PIXELS * 1.01


def test_a_figure_that_cannot_fit_is_a_structured_error(root):
    contract = {**BAR, "style": {"title": "long title " * 500}}
    result = call(create_server([root]), "render_chart", contract=contract,
                  path="sales.csv")
    assert result.is_error
    assert payload(result) == {"ok": False, "errors": [{
        "code": "IMAGE_TOO_LARGE", "path": "style",
        "message": "the drawn figure does not fit in the pixel limit",
        "hint": "shorten titles and labels, or use fewer facets or more facet columns"}]}


def test_concurrent_renders(root):
    async def run():
        async with Client(create_server([root])) as client:
            results = []

            async def one(theme):
                contract = {**BAR, "style": {"theme": theme}}
                results.append(await client.call_tool(
                    "render_chart", {"contract": contract, "path": "sales.csv"}))

            async with anyio.create_task_group() as group:
                for theme in ["clean", "dark"] * 4:
                    group.start_soon(one, theme)
            return results

    results = anyio.run(run)
    assert len(results) == 8 and not any(r.is_error for r in results)


def test_stdio_round_trip(root):
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "jsonplot.mcp", "--root", str(root)])

    async def run():
        with anyio.fail_after(60):
            async with Client(stdio_client(params)) as client:
                assert client.server_info.name == "jsonplot"
                assert len((await client.list_tools()).tools) == 5

                described = await client.call_tool("describe_data", {"path": "sales.csv"})
                assert "region" in payload(described)["columns"]

                failed = await client.call_tool(
                    "render_chart", {"contract": BROKEN, "path": "sales.csv"})
                assert failed.is_error and codes(failed) == ["COLUMN_NOT_FOUND"]

                fixed = await client.call_tool(
                    "render_chart", {"contract": BAR, "path": "sales.csv"})
                assert not fixed.is_error
                png_size(fixed)

    anyio.run(run)


def test_refuses_the_filesystem_root_by_default():
    done = subprocess.run([sys.executable, "-m", "jsonplot.mcp"], cwd=os.path.abspath(os.sep),
                          input="", capture_output=True, text=True, timeout=60)
    assert done.returncode == 2
    assert "--root" in done.stderr and done.stdout == ""


def test_importing_jsonplot_does_not_need_mcp():
    code = (
        "import sys; sys.modules['mcp'] = None\n"
        "import jsonplot, jsonplot.cli\n"
        "try:\n"
        "    import jsonplot.mcp\n"
        "except ModuleNotFoundError as exc:\n"
        "    print(exc)\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          check=True, timeout=60)
    assert "pip install 'jsonplot[mcp]'" in done.stdout


def test_the_cli_starts_the_same_server(root, monkeypatch, capsys):
    started = []
    monkeypatch.setattr(server_module, "create_server", lambda roots, **kw: started.append(
        (roots, kw)) or type("Server", (), {"run": lambda self, transport: None})())
    assert cli.main(["mcp", "--root", str(root), "--max-file-mb", "1"]) == 0
    assert started == [([str(root)], {"max_file_bytes": 1024 * 1024})]
    with pytest.raises(SystemExit) as stop:
        cli.main(["mcp", "--help"])
    assert stop.value.code == 0
    assert "usage: jsonplot mcp" in capsys.readouterr().out


def test_the_cli_says_what_to_install_without_the_sdk():
    code = ("import sys; sys.modules['mcp'] = None\n"
            "from jsonplot import cli\n"
            "sys.exit(cli.main(['mcp']))\n")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 2
    assert "pip install 'jsonplot[mcp]'" in done.stderr and "Traceback" not in done.stderr


def test_nested_json_is_described(root):
    (root / "orders.json").write_text(json.dumps(
        [{"id": 1, "amount": 5, "tags": ["a"]}, {"id": 2, "amount": 7, "tags": []}]))
    server = create_server([root])
    described = call(server, "describe_data", path="orders.json")
    assert not described.is_error
    assert payload(described)["columns"]["tags"]["inferred_type"] == "nested"
    assert not call(server, "get_contract", path="orders.json").is_error


# --------------------------------------------------------------------------
# second review round
# --------------------------------------------------------------------------


@pytest.mark.parametrize("roots", [[], [""], ["  "]])
def test_no_root_is_not_the_working_directory(roots, root, monkeypatch):
    monkeypatch.chdir(root)
    with pytest.raises(ValueError):
        create_server(roots)


def test_an_empty_root_option_does_not_start(root, monkeypatch):
    monkeypatch.chdir(root)
    with pytest.raises(SystemExit):
        server_module.main(["--root", ""])


def test_the_contract_of_a_wide_file_is_bounded(root):
    header = ",".join(f"c{i}" for i in range(3000))
    row = ",".join(["x" * 50_000] + ["1"] * 2999)
    (root / "wide.csv").write_text(f"{header}\n{row}\n")
    server = create_server([root])
    plain = call(server, "get_contract").content[0].text
    wide = call(server, "get_contract", path="wide.csv").content[0].text
    assert len(wide) - len(plain) < 25_000
    assert "2800 more columns" in wide


def test_a_suggested_path_works(root):
    (root / "sub").mkdir()
    (root / "sub" / "sales.csv").write_text(CSV)
    server = create_server([root])
    for sent in ("sub/salez.csv", str(root / "sub" / "salez.csv")):
        [suggested] = payload(call(server, "describe_data", path=sent))[
            "errors"][0]["did_you_mean"]
        assert "sub" in suggested
        assert not call(server, "describe_data", path=suggested).is_error


def test_every_listed_file_can_be_read(root):
    cache = root / ".cache"
    cache.mkdir()
    (cache / "abc").write_text(CSV)
    (cache / "x.csv").write_text(CSV)
    (root / "noext").write_text(CSV)
    for name, target in (("a.csv", cache / "abc"), ("b.csv", cache / "x.csv"),
                         ("c.csv", root / "noext"), ("d.csv", root / "sales.csv")):
        (root / name).symlink_to(target)
    server = create_server([root])
    listed = [f["path"] for f in payload(call(server, "list_data"))["files"]]
    assert {os.path.basename(p) for p in listed} == {"d.csv", "sales.csv"}
    assert not any(call(server, "describe_data", path=p).is_error for p in listed)


@pytest.mark.parametrize("flip", [False, True])
def test_a_hidden_root_is_allowed_in_any_order(root, flip):
    private = root / ".priv"
    private.mkdir()
    (private / "p.csv").write_text(CSV)
    roots = [root, private]
    server = create_server(roots[::-1] if flip else roots)
    assert not call(server, "describe_data", path=str(private / "p.csv")).is_error


def test_an_overlong_name_is_an_invalid_path(root):
    result = call(create_server([root]), "describe_data", path="a" * 300 + ".csv")
    assert codes(result) in (["INVALID_PATH"], ["FILE_NOT_FOUND"], ["DATA_UNREADABLE"])
    assert str(root) not in result.content[0].text


def test_infinite_values_are_still_json(root):
    (root / "inf.csv").write_text("v\n1.5\ninf\n")
    text = call(create_server([root]), "describe_data", path="inf.csv").content[0].text

    def refuse(name):
        raise AssertionError(name)

    assert json.loads(text, parse_constant=refuse)["columns"]["v"]["max"] == "inf"


def test_a_refused_value_does_not_hide_the_rest():
    df = pd.DataFrame({"region": ["a", "b"], "revenue": [1, 2]})
    errors = server_module._validate({"viz_type": "bar", "x_axis": "regionn", "y_axis": "revenue",
                                      "agg": "total", "output": {"path": "x.png"}}, df)
    assert [(e.code, e.path) for e in errors] == [
        ("INVALID_VALUE", "encoding.y.aggregate"), ("COLUMN_NOT_FOUND", "encoding.x.field"),
        ("OUTPUT_PATH_NOT_ALLOWED", "output.path")]
