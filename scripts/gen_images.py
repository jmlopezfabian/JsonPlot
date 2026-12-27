"""The images the README and the guides embed, drawn from the examples.

    uv run python scripts/gen_images.py
    uv run --with playwright python scripts/gen_images.py --screenshots

They are committed, unlike the gallery's: GitHub and PyPI show the README
without building anything. Run this after changing how charts look. The second
form also photographs the two example apps, in the Chrome already installed.
"""

from __future__ import annotations

import io
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))

import jsonplot as jp  # noqa: E402
from jsonplot import agent  # noqa: E402
from gallery import CONTRACTS  # noqa: E402
from sample_data import sales  # noqa: E402

OUT = ROOT / "docs" / "images"

#: file name -> the contract that draws it, as the page beside it states it
SINGLE = {
    "hero": {
        "viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum",
        "title": "Revenue by region",
    },
    "dialect": {
        "viz_type": "bar", "x_axis": "date", "y_axis": "revenue",
        "group_by": "region", "agg": "sum", "time_unit": "quarter",
    },
    "horizontal": {
        "mark": "bar", "encoding": {
            "x": {"field": "revenue", "type": "Q", "aggregate": "sum"},
            "y": {"field": "region", "type": "N"}},
    },
    "layers": CONTRACTS["15_layers"],
    "heatmap": CONTRACTS["13_heatmap"],
    "dark": {**CONTRACTS["05_time_series"], "theme": "dark"},
}

#: The README's visual review, at the size each contract asks for. The second is
#: what `deepseek-flash` answered when `agent.repair` showed it the first.
CROWDED = {
    "viz_type": "bar", "x_axis": "date", "y_axis": "revenue", "group_by": "region",
    "agg": "sum", "time_unit": "month", "title": "Revenue by month and region",
    "annotate": True, "figsize": [4, 3],
}
REVIEW = {
    "review_before": CROWDED,
    "review_after": {**CROWDED, "annotate": False, "figsize": [16, 7], "legend": "right"},
}

#: The chart types at a glance, left to right and top to bottom.
SHEET = ["02_grouped_bars", "05_time_series", "06_stacked_area",
         "07_scatter", "09_histogram", "10_box",
         "13_heatmap", "12_seaborn", "15_layers"]

CHROME_SIZE = {"width": 1280, "height": 900}

#: Streamlit's empty header and hover toolbar, which are not what is shown here.
TRIM = """
[data-testid=stHeader], [data-testid=stElementToolbar] {display: none}
[data-testid=stMainBlockContainer] {padding-top: 2rem; padding-bottom: 1rem}
"""


def drawn(contract: dict, df, figsize, dpi: int) -> Image.Image:
    fig = jp.plot({**contract, "figsize": list(figsize)}, df)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    return Image.open(buffer).convert("RGB")


def save(image: Image.Image, name: str) -> None:
    # charts are a few flat colors: a palette halves the file and looks the same
    image.quantize(256, dither=Image.Dither.NONE).save(OUT / f"{name}.png", optimize=True)
    print(f"docs/images/{name}.png  {(OUT / f'{name}.png').stat().st_size // 1024} KB")


def sheet(df, width: int = 560, height: int = 380) -> Image.Image:
    page = Image.new("RGB", (3 * width, 3 * height), "white")
    for i, name in enumerate(SHEET):
        tile = drawn(CONTRACTS[name], df, (6.2, 3.8), 110)
        tile.thumbnail((width - 24, height - 24), Image.Resampling.LANCZOS)
        x, y = i % 3 * width, i // 3 * height
        page.paste(tile, (x + (width - tile.width) // 2, y + (height - tile.height) // 2))
    return page


def charts() -> None:
    df = sales()
    for name, contract in SINGLE.items():
        save(drawn(contract, df, (8, 4.2), 120), name)
    for name, contract in REVIEW.items():
        image = Image.open(io.BytesIO(agent.preview(contract, df).png)).convert("RGB")
        image.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
        save(image, name)
    save(sheet(df), "chart_types")


# --------------------------------------------------------------------------
# Screenshots
# --------------------------------------------------------------------------


def screenshots() -> None:
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport=CHROME_SIZE, device_scale_factor=1.5)
        with app("dashboard_app.py") as url:
            open_app(page, url, "[data-testid=stVegaLiteChart] canvas, "
                                "[data-testid=stVegaLiteChart] svg")
            shot(page, "dashboard", {"x": 0, "y": 36, "width": 1280, "height": 790})
            chart = page.locator("[data-testid=stVegaLiteChart]").first
            box = chart.bounding_box()
            hover_a_mark(page, box)
            margin = 12
            shot(page, "tooltip", {"x": box["x"] - margin, "y": box["y"] - margin,
                                   "width": box["width"] + 2 * margin,
                                   "height": box["height"] + 2 * margin})
        with app("streamlit_app.py") as url:
            open_app(page, url, "[data-testid=stImage] img")
            shot(page, "editor", {"x": 0, "y": 36, "width": 1280, "height": 700})
            page.locator("[data-testid=stSelectbox] input").first.click()
            page.get_by_role("option", name="A contract that fails").click()
            page.locator("[data-testid=stAlert]").first.wait_for()
            page.wait_for_timeout(800)
            shot(page, "errors", {"x": 0, "y": 36, "width": 1280, "height": 700})
        browser.close()


class app:
    """One example, served for as long as the block runs."""

    def __init__(self, script: str):
        with socket.socket() as probe:  # a free port: a server left running must not answer
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        self.command = [sys.executable, "-m", "streamlit", "run",
                        str(ROOT / "examples" / script), "--server.port", str(port),
                        "--server.headless", "true", "--theme.base", "light",
                        "--client.toolbarMode", "minimal",
                        "--browser.gatherUsageStats", "false"]
        self.url = f"http://localhost:{port}"

    def __enter__(self) -> str:
        self.log = tempfile.TemporaryFile()
        self.process = subprocess.Popen(self.command, stdout=self.log,
                                        stderr=subprocess.STDOUT)
        for _ in range(60):
            if self.process.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"{self.url}/_stcore/health", timeout=1)
                return self.url
            except OSError:
                time.sleep(0.5)
        self.process.terminate()
        self.process.wait()
        self.log.seek(0)
        said = self.log.read().decode(errors="replace")[-2000:]
        raise RuntimeError(f"{self.url} did not start:\n{said}")

    def __exit__(self, *_) -> None:
        self.process.terminate()
        self.process.wait()
        self.log.close()


def open_app(page, url: str, ready: str) -> None:
    page.goto(url)
    page.locator(ready).first.wait_for(timeout=30_000)
    page.add_style_tag(content=TRIM)
    page.wait_for_timeout(1500)  # charts resize once after they appear


def hover_a_mark(page, box) -> None:
    """Move along the chart until a tooltip answers."""
    for across in range(35, 80, 1):
        for down in (30, 40, 50, 60):
            page.mouse.move(box["x"] + box["width"] * across / 100,
                            box["y"] + box["height"] * down / 100)
            page.wait_for_timeout(15)
            if page.locator("#vg-tooltip-element.visible").count():
                page.wait_for_timeout(200)
                return
    raise RuntimeError("no mark answered the pointer")


def shot(page, name: str, clip: dict | None = None) -> None:
    data = page.screenshot(clip=clip) if clip else page.screenshot()
    save(Image.open(io.BytesIO(data)).convert("RGB"), name)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    charts()
    if "--screenshots" in sys.argv[1:]:
        screenshots()
