"""The README's GIF: request, contract, error, corrected contract, chart.

    uv run python scripts/gen_gif.py

Nothing in it is written by hand. The request and both contracts are one
exchange recorded in `evals/runs/` (only re-indented), the error is what
`jp.validate` says about the first answer now, and the chart is `jp.plot` of the
second, on the DataFrame the request was asked about.
"""

from __future__ import annotations

import io
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from jsonplot_evals import dataset, frames  # noqa: E402
from jsonplot_evals.store import Store  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import jsonplot as jp  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images" / "repair_loop.gif"

MODEL = "qwen2.5:7b-instruct"
ITEM = "weather.box_station_max"

SIZE = (860, 500)
INK, MUTED, LINE = "#1f2328", "#59636e", "#d1d9e0"
PANEL, BLUE = "#f6f8fa", "#0969da"
RED, RED_BG = "#b42318", "#ffebe9"
GREEN, GREEN_BG = "#116329", "#dafbe1"

FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
STEPS = ["Request", "Contract", "Error", "Fix", "Chart"]


def font(size: int, name: str = "DejaVuSans") -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / f"{name}.ttf"), size)


def mono(size: int = 14) -> ImageFont.FreeTypeFont:
    return font(size, "DejaVuSansMono")


def exchange() -> tuple:
    """The request, its DataFrame, the model's two answers and what was wrong
    with the first."""
    item = next(i for i in dataset.load("v2").items if i.id == ITEM)
    store = Store.for_run("v2-baseline", MODEL)
    first, second = (json.loads(store.get(ITEM, "briefing+repair", turn).raw)
                     for turn in (0, 1))
    df = frames.load(item.frame)
    errors = jp.validate(first, df)
    assert errors and not jp.validate(second, df), "the recorded exchange no longer holds"
    return item.request, df, first, second, errors


def contract_lines(spec: dict) -> list[str]:
    """One channel property per line, so the line that changes stands out."""
    lines = ['{"viz_type": %s,' % json.dumps(spec["viz_type"]), ' "encoding": {']
    for name, channel in spec["encoding"].items():
        lines.append(f'  "{name}": {{')
        lines += [f"    {json.dumps(k)}: {json.dumps(v)}," for k, v in channel.items()]
        lines[-1] = lines[-1].rstrip(",") + "},"
    lines[-1] = lines[-1].rstrip(",") + "},"
    rest = [f' {json.dumps(k)}: {json.dumps(v)},' for k, v in spec.items()
            if k not in ("viz_type", "encoding")]
    lines += rest
    lines[-1] = lines[-1].rstrip(",") + "}"
    return lines


def page(step: int, request: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    image = Image.new("RGB", SIZE, "white")
    draw = ImageDraw.Draw(image)
    x = 24
    for n, name in enumerate(STEPS):
        on = n == step
        label = f"{n + 1}  {name}"
        width = int(draw.textlength(label, font(15, "DejaVuSans-Bold"))) + 24
        draw.rounded_rectangle((x, 16, x + width, 48), 16, fill=BLUE if on else PANEL)
        draw.text((x + 12, 32), label, font=font(15, "DejaVuSans-Bold"),
                  fill="white" if on else MUTED, anchor="lm")
        x += width + 10
    draw.text((24, 80), "You ask:", font=font(16), fill=MUTED, anchor="lm")
    draw.text((104, 80), f"“{request}”", font=font(19, "DejaVuSans-Bold"), fill=INK,
              anchor="lm")
    draw.line((24, 104, SIZE[0] - 24, 104), fill=LINE)
    draw.text((SIZE[0] // 2, SIZE[1] - 18),
              "The model writes data, not code. Nothing it writes is executed.",
              font=font(14), fill=MUTED, anchor="mm")
    return image, draw


def panel(draw, box, title: str, color: str = INK, fill: str = PANEL) -> None:
    draw.rounded_rectangle(box, 10, fill=fill, outline=LINE)
    draw.text((box[0] + 16, box[1] + 22), title, font=font(15, "DejaVuSans-Bold"),
              fill=color, anchor="lm")


def code(draw, box, lines: list[str], mark: str = "", bg: str = "", ink: str = INK):
    """The lines of a contract; the one holding `mark` is highlighted."""
    x, y = box[0] + 16, box[1] + 46
    for text in lines:
        hit = bool(mark) and mark in text
        if hit:
            draw.rectangle((box[0] + 6, y - 2, box[2] - 6, y + 19), fill=bg)
        draw.text((x, y), text, font=mono(), fill=ink if hit else INK)
        y += 22


def chart(spec: dict, df, size: tuple[int, int]) -> Image.Image:
    fig = jp.plot(spec, df)
    fig.set_size_inches(size[0] / 100, size[1] / 100)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100)
    plt.close(fig)
    return Image.open(buffer).convert("RGB")


def scenes() -> list[tuple[Image.Image, int]]:
    """Each frame and how long it stays, in milliseconds."""
    request, df, first, second, errors = exchange()
    left, right = (24, 122, 424, 460), (440, 122, 836, 460)
    before, after = contract_lines(first), contract_lines(second)
    out = []

    image, draw = page(0, request)
    panel(draw, (24, 122, 836, 460), "The model gets the contract's rules and your columns")
    columns = ", ".join(df.columns)
    draw.text((40, 180), f"columns: {columns}", font=mono(15), fill=INK)
    draw.text((40, 216), "and answers with JSON, which is checked before anything is drawn.",
              font=font(16), fill=MUTED)
    out.append((image, 2000))

    image, draw = page(1, request)
    panel(draw, left, f"{MODEL} answers")
    code(draw, left, before)
    out.append((image, 2000))

    image, draw = page(2, request)
    panel(draw, left, f"{MODEL} answers")
    code(draw, left, before, '"aggregate"', RED_BG, RED)
    panel(draw, right, "jp.validate(spec, df): nothing is drawn", RED)
    error = errors[0]
    y = 168
    for key in ("code", "path", "message", "hint"):
        draw.text((456, y), key, font=font(13, "DejaVuSans-Bold"), fill=MUTED)
        y += 19
        for row in textwrap.wrap(str(getattr(error, key)), 44):
            draw.text((456, y), row, font=mono(), fill=RED if key == "code" else INK)
            y += 20
        y += 10
    out.append((image, 4500))

    image, draw = page(3, request)
    panel(draw, left, "Sent back the error, it corrects")
    code(draw, left, after, '"quantitative"', GREEN_BG, GREEN)
    panel(draw, right, "jp.validate(spec, df)", GREEN)
    draw.text((456, 172), "[]", font=mono(30), fill=GREEN)
    draw.text((456, 222), "No errors. Safe to draw.", font=font(16), fill=INK)
    out.append((image, 3000))

    image, draw = page(4, request)
    drawn = chart(second, df, (900, 340))
    drawn.thumbnail((812, 350), Image.Resampling.LANCZOS)
    image.paste(drawn, ((SIZE[0] - drawn.width) // 2, 112))
    out.append((image, 4500))
    return out


def main() -> None:
    frames_, times = zip(*scenes())
    # one palette for every frame, so the flat colors do not shimmer
    strip = Image.new("RGB", (SIZE[0], SIZE[1] * len(frames_)), "white")
    for n, frame in enumerate(frames_):
        strip.paste(frame, (0, n * SIZE[1]))
    palette = strip.quantize(128, dither=Image.Dither.NONE)
    first, *rest = (f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames_)
    first.save(OUT, save_all=True, append_images=rest, duration=list(times), loop=0,
               optimize=True)
    print(f"{OUT.relative_to(ROOT)}  {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
