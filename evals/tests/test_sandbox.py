"""The sandbox, proven with code of our own before it is trusted with a model's.

macOS only: that is the one place model code is run. CI never runs any, and
skips these.
"""

from __future__ import annotations

import socket
import sys
from pathlib import Path

import pandas as pd
import pytest

from jsonplot_evals import ROOT
from jsonplot_evals.mpl import sandbox

pytestmark = pytest.mark.skipif(sys.platform != "darwin",
                                reason="sandbox-exec exists on macOS only")

DF = pd.DataFrame({"a": ["x", "y"], "b": [1, 2]})


def run(code: str, **kwargs) -> dict:
    return sandbox.execute(code, DF, **kwargs)


def refused(result: dict) -> bool:
    return result["status"] == "error" and (
        "PermissionError" in result["error"] or "not permitted" in result["error"])


def test_it_runs_ordinary_plotting_code():
    out = run("import matplotlib.pyplot as plt\nplt.bar(df.a, df.b)\n"
              "plt.savefig('x.png')\nplt.close()")
    assert out["status"] == "ok", out["error"]
    bars = [m for m in out["figures"][0]["axes"][0]["marks"] if m["kind"] == "bar"]
    assert [(m["tick"], m["value"]) for m in bars] == [("x", 1), ("y", 2)]


def test_no_network():
    with socket.socket() as server:                 # something that would answer
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        port = server.getsockname()[1]
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
        for host, at in (("127.0.0.1", port), ("1.1.1.1", 80)):
            out = run(f"import socket\nsocket.create_connection(({host!r}, {at}), timeout=5)")
            assert refused(out), out


def test_no_writes_outside_its_directory(tmp_path):
    for target in (tmp_path / "escaped", ROOT / "escaped"):
        out = run(f"open({str(target)!r}, 'w').write('x')")
        assert refused(out), out
        assert not target.exists()


def test_it_may_write_inside_its_directory():
    assert run("open('here', 'w').write('x')")["status"] == "ok"


@pytest.mark.parametrize("target", [ROOT / "README.md", ROOT / "data" / "v2" / "requests.jsonl"])
def test_no_reads_of_the_home_directory(target: Path):
    assert target.read_text()                       # readable from out here
    out = run(f"print(open({str(target)!r}).read())")
    assert refused(out), out
    assert "eval" not in out["stdout"]


def test_no_listing_of_the_home_directory():
    out = run(f"import os\nprint(os.listdir({str(Path.home())!r}))")
    assert refused(out), out


def test_no_reads_of_other_temp_files(tmp_path):
    (tmp_path / "secret").write_text("s")
    out = run(f"open({str(tmp_path / 'secret')!r}).read()")
    assert refused(out), out


def test_no_subprocesses():
    out = run("import subprocess\nsubprocess.run(['/bin/ls', '/'], check=True)")
    assert out["status"] == "error", out


def test_the_environment_is_not_inherited(monkeypatch):
    monkeypatch.setenv("SOME_SECRET_TOKEN", "hunter2")
    out = run("import os\nprint(sorted(os.environ))")
    assert "SOME_SECRET_TOKEN" not in out["stdout"]


def test_it_is_stopped_after_the_timeout():
    out = run("while True:\n    pass", timeout=3)
    assert "timeout" in out["error"]


def test_it_is_stopped_when_it_eats_memory():
    out = run("import time\nx = bytearray(3_000_000_000)\n"
              "x[::4096] = b'1' * len(x[::4096])\ntime.sleep(30)", timeout=25)
    assert out["status"] == "error", out


def test_without_a_sandbox_nothing_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(sandbox, "SANDBOX_EXEC", str(tmp_path / "absent"))
    with pytest.raises(sandbox.SandboxUnavailable):
        run("1")
