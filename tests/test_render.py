"""Phases 02 and 05: the drawing.

Assertions are on artists and labels, not on pixels: an image test breaks with
any matplotlib version bump and never says what actually went wrong.
"""

import base64
import io
import re

import matplotlib.pyplot as plt
import pytest
from matplotlib.animation import FuncAnimation, HTMLWriter, PillowWriter
from matplotlib.figure import Figure
from PIL import Image

import jsonplot as jp
from jsonplot.binding.errors import Code, SpecErrorGroup

TYPES = {
    "bar": {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum"},
    "line": {"viz_type": "line", "x_axis": "date", "y_axis": "revenue", "agg": "sum",
             "time_unit": "month"},
    "area": {"viz_type": "area", "x_axis": "date", "y_axis": "revenue", "agg": "sum",
             "time_unit": "quarter"},
    "scatter": {"viz_type": "scatter", "x_axis": "price", "y_axis": "revenue"},
    "hist": {"viz_type": "hist", "x_axis": "satisfaction"},
    "box": {"viz_type": "box", "x_axis": "region", "y_axis": "price"},
}


@pytest.mark.parametrize("name", list(TYPES))
def test_every_type_draws(df, name):
    fig = jp.plot(TYPES[name], df)
    assert isinstance(fig, Figure)
    assert fig.axes


def test_one_bar_per_category(df):
    fig = jp.plot(TYPES["bar"], df)
    assert len(fig.axes[0].patches) == df["region"].nunique()


def test_one_bar_per_category_and_series(df):
    fig = jp.plot({**TYPES["bar"], "group_by": "channel"}, df)
    assert len(fig.axes[0].patches) == df["region"].nunique() * df["channel"].nunique()


def test_labels_come_from_the_contract(df):
    ax = jp.plot(TYPES["bar"], df).axes[0]
    assert ax.get_xlabel() == "region"
    assert ax.get_ylabel() == "sum(revenue)"


def test_labels_rotate_with_the_chart(df):
    ax = jp.plot({**TYPES["bar"], "orientation": "horizontal"}, df).axes[0]
    assert ax.get_xlabel() == "sum(revenue)"
    assert ax.get_ylabel() == "region"


def test_two_or_more_series_get_a_legend(df):
    fig = jp.plot({**TYPES["bar"], "group_by": "channel"}, df)
    assert fig.legends
    assert {t.get_text() for t in fig.legends[0].get_texts()} == set(df["channel"])


def test_a_single_series_gets_no_legend(df):
    assert not jp.plot(TYPES["bar"], df).legends


def test_color_follows_the_entity(df):
    """Filtering series must not repaint the survivors."""
    full = jp.plot({**TYPES["line"], "group_by": "region"}, df)
    colors = [line.get_color() for line in full.axes[0].lines]
    filtered = jp.plot(
        {**TYPES["line"], "group_by": "region",
         "filters": [{"field": "region", "op": "in",
                      "value": list(df["region"].unique()[:2])}]}, df)
    assert [line.get_color() for line in filtered.axes[0].lines] == colors[:2]


def test_one_facet_per_category(df):
    fig = jp.plot({**TYPES["line"], "encoding":
                   {"facet": {"field": "region", "columns": 2}}}, df)
    visible = [ax for ax in fig.axes if ax.get_visible()]
    assert len(visible) == df["region"].nunique()


def test_both_backends_aggregate_identically(df):
    spec = {**TYPES["bar"], "group_by": "channel"}
    a = jp.build_frame(spec, df)
    b = jp.build_frame({**spec, "backend": "seaborn"}, df)
    assert a.equals(b)


def test_a_backend_that_lacks_the_type(df):
    with pytest.raises(SpecErrorGroup) as exc:
        jp.plot({"viz_type": "area", "backend": "seaborn", "x_axis": "date",
                 "y_axis": "revenue", "agg": "sum"}, df)
    assert exc.value.errors[0].code == Code.RENDERER_NOT_FOUND
    assert "matplotlib" in exc.value.errors[0].hint


def test_validate_refuses_what_the_backend_cannot_draw(df):
    """The promise is that validating is enough. `violin` on matplotlib used to
    pass validation and then raise inside plot(), which is the one failure the
    contract exists to prevent."""
    spec = {"viz_type": "violin", "x_axis": "region", "y_axis": "revenue"}
    errors = jp.validate(spec, df)
    assert [e.code for e in errors] == [Code.RENDERER_NOT_FOUND]
    assert "seaborn" in errors[0].hint

    # and without a DataFrame: which backends exist is not a question about data
    assert [e.code for e in jp.validate(spec)] == [Code.RENDERER_NOT_FOUND]


def test_what_validate_accepts_draws(df):
    spec = {"viz_type": "violin", "backend": "seaborn",
            "x_axis": "region", "y_axis": "revenue"}
    assert jp.validate(spec, df) == []
    assert isinstance(jp.plot(spec, df), Figure)


@pytest.mark.parametrize("fmt,kind", [("png", bytes), ("svg", str), ("base64", str)])
def test_output_formats(df, fmt, kind):
    out = jp.plot(TYPES["bar"], df, output=fmt)
    assert isinstance(out, kind) and len(out) > 500
    if fmt == "png":
        assert out[:4] == b"\x89PNG"
    if fmt == "svg":
        assert "<svg" in out
    if fmt == "base64":
        assert base64.b64decode(out)[:4] == b"\x89PNG"


def test_an_invalid_contract_never_reaches_matplotlib(df):
    with pytest.raises(SpecErrorGroup) as exc:
        jp.plot({"viz_type": "bar", "x_axis": "missing", "y_axis": "revenue",
                 "agg": "sum"}, df)
    assert exc.value.errors[0].code == Code.COLUMN_NOT_FOUND
    assert exc.value.to_list()[0]["path"] == "encoding.x.field"


def _saved(fig, **kwargs):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=100, **kwargs)
    return plt.imread(io.BytesIO(buffer.getvalue()))


@pytest.mark.parametrize("extra", [
    {"title": "Revenue by region"},
    {"group_by": "channel", "legend": "right"},
    {"title": "Revenue by region", "figsize": [4, 3]},
    {"title": "Revenue by region", "facet": "channel", "legend": "right"},
])
def test_a_plain_savefig_cuts_nothing_off(df, extra):
    fig = jp.plot({"viz_type": "bar", "x_axis": "region", "y_axis": "revenue",
                   "agg": "sum", **extra}, df)
    image = _saved(fig)
    for edge in (image[0], image[-1], image[:, 0], image[:, -1]):
        assert (edge == image[0, 0]).all(), "something is drawn on the edge of the file"
    assert (image == _saved(fig, bbox_inches="tight")).all()


def test_the_exact_canvas_can_still_be_asked_for(df):
    fig = jp.plot({"viz_type": "bar", "x_axis": "region", "y_axis": "revenue",
                   "agg": "sum", "figsize": [5, 3]}, df)
    assert _saved(fig, bbox_inches=None).shape[:2] == (300, 500)
    with plt.rc_context({"savefig.bbox": "tight"}):
        assert _saved(fig, bbox_inches=None).shape[:2] == (300, 500)


SMALL = {"viz_type": "bar", "x_axis": "region", "y_axis": "revenue", "agg": "sum",
         "title": "Revenue", "figsize": [4, 3], "group_by": "channel", "legend": "right"}


@pytest.mark.parametrize("by_hand", [False, True])
@pytest.mark.parametrize("writer", [PillowWriter, HTMLWriter])
def test_animation_frames_keep_the_size_of_the_canvas(df, tmp_path, writer, by_hand):
    fig = jp.plot(SMALL, df)
    writer = writer(fps=2)
    out = tmp_path / ("chart.gif" if isinstance(writer, PillowWriter) else "chart.html")

    def update(i):
        fig.axes[0].set_ylabel("revenue\n" * i)

    if by_hand:
        with writer.saving(fig, out, dpi=100):
            for i in range(2):
                update(i)
                writer.grab_frame()
    else:
        FuncAnimation(fig, update, frames=2).save(out, writer=writer, dpi=100)
    images = [out] if out.suffix == ".gif" else list(tmp_path.rglob("*.png"))
    assert images and {Image.open(f).size for f in images} == {(400, 300)}


@pytest.mark.parametrize("by_hand", [False, True])
def test_embedded_animation_frames_keep_the_size_of_the_canvas(df, tmp_path, by_hand):
    fig = jp.plot(SMALL, df)

    def update(i):
        fig.axes[0].set_ylabel("revenue\n" * i)

    if by_hand:
        writer = HTMLWriter(fps=2, embed_frames=True)
        with writer.saving(fig, tmp_path / "chart.html", dpi=fig.dpi):
            for i in range(2):
                update(i)
                writer.grab_frame()
        page = (tmp_path / "chart.html").read_text()
    else:
        page = FuncAnimation(fig, update, frames=2).to_jshtml()
    frames = re.findall(r'data:image/png;base64,([^"]+)"', page)
    sizes = {Image.open(io.BytesIO(base64.b64decode(f.replace("\\\n", "")))).size
             for f in frames}
    assert len(frames) == 2 and sizes == {(4 * fig.dpi, 3 * fig.dpi)}


def test_every_way_of_saving_one_image_is_fitted(df, tmp_path):
    fig = jp.plot(SMALL, df)
    whole = _saved(fig, bbox_inches="tight").shape
    fig.savefig(tmp_path / "path.png", dpi=100)
    fig.savefig(tmp_path / "backend.png", dpi=100, backend="agg")
    with open(tmp_path / "open.png", "wb") as file:
        fig.savefig(file, dpi=100)
    plt.figure(fig.number)
    plt.savefig(tmp_path / "pyplot.png", dpi=100)
    saved = list(tmp_path.glob("*.png"))
    assert len(saved) == 4 and {plt.imread(f).shape for f in saved} == {whole}


def test_raw_pixels_keep_the_size_of_the_canvas(df, tmp_path):
    fig = jp.plot(SMALL, df)
    fig.savefig(tmp_path / "a.raw", dpi=100)
    fig.savefig(tmp_path / "b", format="rgba", dpi=100)
    with plt.rc_context({"savefig.format": "raw"}):
        fig.savefig(buffer := io.BytesIO(), dpi=100)
    assert {(tmp_path / "a.raw").stat().st_size, (tmp_path / "b").stat().st_size,
            len(buffer.getvalue())} == {400 * 300 * 4}
    with plt.rc_context({"savefig.bbox": "tight"}):
        fig.savefig(buffer := io.BytesIO(), format="rgba", dpi=100)
    assert len(buffer.getvalue()) == 400 * 300 * 4


def test_a_movie_writer_from_elsewhere_gets_the_exact_canvas(df, tmp_path):
    class Writer(PillowWriter):
        def grab_frame(self, **kwargs):
            self.fig.savefig(buffer := io.BytesIO(), format="png", dpi=self.dpi, **kwargs)
            self._frames.append(Image.open(buffer).convert("RGB"))

    fig = jp.plot(SMALL, df)
    FuncAnimation(fig, lambda i: fig.axes[0].set_ylabel("revenue\n" * i), frames=2).save(
        tmp_path / "chart.gif", writer=(writer := Writer(fps=2)), dpi=100)
    assert {frame.size for frame in writer._frames} == {(400, 300)}


def test_the_save_button_of_a_window_is_fitted(df, tmp_path):
    """Its code calls savefig from the module of the GUI backend."""
    fig = jp.plot(SMALL, df)
    exec("fig.savefig(path, dpi=100)",
         {"__name__": "matplotlib.backends.backend_qt", "fig": fig,
          "path": tmp_path / "chart.png"})
    assert (plt.imread(tmp_path / "chart.png").shape
            == _saved(fig, bbox_inches="tight").shape)


@pytest.mark.parametrize("backend", ["pdf", "pgf"])
def test_pdf_pages_ask_for_the_exact_canvas(df, monkeypatch, tmp_path, backend):
    """On what reaches matplotlib: compiling pgf needs LaTeX."""
    module = pytest.importorskip(f"matplotlib.backends.backend_{backend}")
    asked = []
    monkeypatch.setattr(Figure, "savefig", lambda self, fname, **kw: asked.append(kw))
    pages = module.PdfPages(tmp_path / "book.pdf")
    pages.savefig(jp.plot(SMALL, df))
    assert len(asked) == 1 and "bbox_inches" not in asked[0]
