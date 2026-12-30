"""Model-written code, run where it can do no harm. macOS only.

Each answer runs in its own process: `sandbox-exec` with everything denied unless
listed (no network, no subprocesses, writes only in a fresh temp directory, reads
only of that directory, the interpreter, the virtualenv and the system's own
libraries), a minimal environment, a CPU limit, a wall-clock timeout and a
memory watchdog. Without `sandbox-exec` this module refuses to run anything.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
CHILD = Path(__file__).with_name("child.py")
TIMEOUT = 60.0
CPU_SECONDS = 45
MEMORY_MB = 2048


class SandboxUnavailable(RuntimeError):
    """No way to run code safely here, so it is not run."""


def profile(work: Path) -> str:
    """The sandbox profile for one run in `work`."""
    venv = Path(sys.prefix).resolve()
    base = Path(sys.base_prefix).resolve()
    readable = [work, venv, base, Path(sys.prefix), Path("/System"), Path("/usr/lib"),
                Path("/usr/share"), Path("/Library/Fonts"),
                Path("/private/var/db/dyld"), Path("/private/var/db/timezone")]
    q = json.dumps                                  # quoting an SBPL string
    return "\n".join([
        "(version 1)",
        "(deny default)",
        "(allow process-exec",
        f"  (subpath {q(str(venv))}) (subpath {q(str(base))}))",
        "(allow sysctl-read)",
        # stat only: path resolution needs it, and it reveals no contents
        "(allow file-read-metadata)",
        "(allow file-read*",
        '  (literal "/") (literal "/dev/null") (literal "/dev/urandom")',
        '  (literal "/dev/random")',
        *[f"  (subpath {q(str(p))})" for p in readable],
        ")",
        f'(allow file-write* (subpath {q(str(work))}) (literal "/dev/null"))',
    ])


def environment(work: Path) -> dict[str, str]:
    return {"PATH": "/usr/bin:/bin", "HOME": str(work), "TMPDIR": str(work),
            "MPLCONFIGDIR": str(work / "mpl"), "MPLBACKEND": "Agg",
            "LANG": "en_US.UTF-8", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}


@lru_cache(maxsize=1)
def _font_cache() -> Path:
    """matplotlib's font list, built once by trusted code: building it inside
    the sandbox would need a subprocess."""
    cache = Path(tempfile.mkdtemp(prefix="jsonplot-fonts-")).resolve()
    subprocess.run([sys.executable, "-I", "-c", "import matplotlib.font_manager"],
                   env={**environment(cache), "MPLCONFIGDIR": str(cache)},
                   check=True, capture_output=True)
    return cache


def spawn(work: Path, argv: list[str], timeout: float = TIMEOUT,
          memory_mb: int = MEMORY_MB) -> tuple[int | None, str, str, str]:
    """(exit code, stdout, stderr, why it was killed) of `argv` sandboxed in `work`."""
    if sys.platform != "darwin" or not os.access(SANDBOX_EXEC, os.X_OK):
        raise SandboxUnavailable("sandbox-exec is not available; model code is only "
                                 "run on macOS, inside it")
    work = work.resolve()
    killed = ""
    with (work / "stdout").open("w+") as out, (work / "stderr").open("w+") as err:
        proc = subprocess.Popen(
            [SANDBOX_EXEC, "-p", profile(work), *argv], cwd=work, env=environment(work),
            stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
        started = time.monotonic()
        while proc.poll() is None:
            if time.monotonic() - started > timeout:
                killed = f"timeout: still running after {timeout:.0f} seconds"
            else:
                rss = subprocess.run(["/bin/ps", "-o", "rss=", "-p", str(proc.pid)],
                                     capture_output=True, text=True).stdout.strip()
                if rss and int(rss) > memory_mb * 1024:
                    killed = f"memory: more than {memory_mb} MB"
            if killed:
                proc.kill()
                proc.wait()
                break
            time.sleep(0.05)
        out.seek(0)
        err.seek(0)
        return proc.returncode, out.read(4000), err.read(4000), killed


def execute(code: str, df: pd.DataFrame, images: Path | None = None,
            timeout: float = TIMEOUT) -> dict:
    """Run `code` on a copy of `df` in the sandbox and describe what it drew.

    The result is parsed as JSON and nothing else: what comes back from the
    sandbox is data, never something to load or run.
    """
    with tempfile.TemporaryDirectory(prefix="jsonplot-run-") as tmp:
        work = Path(tmp).resolve()
        shutil.copy(CHILD, work / "child.py")
        shutil.copytree(_font_cache(), work / "mpl")
        df.to_pickle(work / "df.pkl")
        (work / "code.py").write_text(code, encoding="utf-8")
        code_, stdout, stderr, killed = spawn(
            work, [sys.executable, "-I", "-B", str(work / "child.py"), str(CPU_SECONDS)],
            timeout)
        result = work / "result.json"
        if killed:
            out = {"status": "error", "error": killed, "figures": []}
        elif code_ == 0 and result.is_file() and not result.is_symlink():
            out = json.loads(result.read_text(encoding="utf-8"))
        else:
            out = {"status": "error", "figures": [],
                   "error": f"the process died (exit {code_}): {stderr[-1500:]}"}
        out["stdout"] = stdout[:2000]
        out["error"] = _portable(out["error"], work)
        out["stdout"] = _portable(out["stdout"], work)
        if images:
            for png in sorted(work.glob("figure*.png")):
                if not png.is_symlink():
                    images.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(png, images.parent / f"{images.name}.{png.name}")
        return out


def _portable(text: str, work: Path) -> str:
    """Tracebacks without this machine's paths: they are committed, and they are
    part of the repair prompt."""
    for path, name in ((str(work), "."), (sys.prefix, "venv"),
                       (str(Path(sys.base_prefix).resolve()), "python"),
                       (sys.base_prefix, "python"), (str(Path.home()), "~")):
        text = text.replace(path, name)
    return text
