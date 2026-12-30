"""Small Matplotlib helpers for multi-panel scientific figures (Python 3.10+).

Install: python -m pip install "matplotlib>=3.7" "pymupdf>=1.24.3"
PyMuPDF is optional unless you use add_pdf() or add_svg().

Example
-------
import figure_tools as ft

ft.publication_style()
fig, ax = ft.make_figure(["aaaa", "bcde"], height_ratios=[2, 1])
ax["a"].plot([0, 1], [0, 1])
ft.add_svg(ax["b"], "device.svg")
# Fill the remaining panels using your existing functions with ax=ax["c"], etc.
ft.label_panels(ax)
ft.save_figure(fig, "exports/figure_1", formats=("pdf", "svg", "png"))

Use a dedicated, otherwise empty panel for each illustration. Crop the source
page to the drawing first. For complex Inkscape effects or linked resources,
export a self-contained PDF in Inkscape and use add_pdf(). Check the preview.
"""

from io import BytesIO
from pathlib import Path
import xml.etree.ElementTree as ET

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.image import AxesImage
import numpy as np

MM = 1 / 25.4  # Matplotlib measures the canvas in inches.
SINGLE = 89    # Convenient starting widths in mm. Adjust for your journal.
DOUBLE = 180


# ---- Styling and layout ---------------------------------------------------

def publication_style(**overrides):
    """Set notebook-wide defaults. Call before creating your figures.

    Example: publication_style(**{"font.size": 9, "lines.linewidth": 1.2})
    To undo, use mpl.rcdefaults() or restart the kernel.
    """
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 9,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1,
        "lines.markersize": 3,
        "legend.fontsize": 7,
        "pdf.fonttype": 42,       # Embed TrueType fonts in the PDF.
        "svg.fonttype": "none",   # Keep Matplotlib text editable in Inkscape.
    }
    for axis in ("xtick", "ytick"):
        style[f"{axis}.labelsize"] = 7
        style[f"{axis}.direction"] = "in"
        style[f"{axis}.major.size"] = 3
        style[f"{axis}.major.width"] = 0.7

    style.update(overrides)
    mpl.rcParams.update(style)


def make_figure(mosaic, width=DOUBLE, height=120, *, height_ratios=None,
                width_ratios=None, layout="constrained", **kwargs):
    """Return (fig, axes_dict). Width and height specify the whole page in mm.

    Repeat a letter to span cells. A dot leaves a cell empty.
    Both ["aaaa", "bcde"] and nested lists of panel names work.
    Ratios control grid cells. Labels and colourbars also occupy space.
    Extra arguments such as sharex=True go to plt.subplot_mosaic.
    """
    if width <= 0 or height <= 0:
        raise ValueError("Figure dimensions must be positive.")
    if not isinstance(mosaic, str):
        mosaic = [list(row) for row in mosaic]

    return plt.subplot_mosaic(
        mosaic, figsize=(width * MM, height * MM), layout=layout,
        height_ratios=height_ratios, width_ratios=width_ratios, **kwargs
    )


def panel_size(ax):
    """Return the current plotting area (width, height) in mm, excluding ticks."""
    fig = ax.figure
    fig.canvas.draw()  # Constrained layout only settles when the figure draws.
    box = ax.get_position()
    return tuple(fig.get_size_inches() * [box.width, box.height] / MM)


def label_panels(axes, *, offset=(-4, 4), fontsize=10, **kwargs):
    """Label a dictionary of axes at their upper left. Offset is in points.

    Pass a subset to skip panels, or a new dictionary to rename them.
    Returns annotations so individual labels can be moved with set_position().
    """
    style = dict(ha="right", va="bottom", weight="bold", fontsize=fontsize)
    style.update(kwargs)
    return {
        name: ax.annotate(str(name), xy=(0, 1), xycoords="axes fraction",
                          xytext=offset, textcoords="offset points", **style)
        for name, ax in axes.items()
    }


def add_colorbar(mappable, axes=None, *, label=None, **kwargs):
    """Attach a colourbar to one axis or a list of axes.

    Pass the image returned by imshow or pcolormesh. For a shared bar, use
    the same normalization and colormap for every panel in the group.
    Example: add_colorbar(im, [ax["b"], ax["c"]], label="Current (nA)")
    """
    if axes is None:
        axes = mappable.axes
    bar = mappable.axes.figure.colorbar(mappable, ax=axes, **kwargs)
    if label is not None:
        bar.set_label(label)
    return bar


# ---- External panels ------------------------------------------------------

def add_image(ax, filename, **kwargs):
    """Show a raster file at its original aspect ratio, with axes hidden."""
    image = ax.imshow(plt.imread(filename), aspect="equal", **kwargs)
    ax.set_axis_off()
    return image


def _pymupdf():
    """Keep the vector dependency optional for ordinary Matplotlib users."""
    try:
        import pymupdf
    except ImportError as error:
        raise ImportError("Install vector support with python -m pip install pymupdf") from error
    return pymupdf


def add_svg(ax, filename, *, preview_dpi=160):
    """Load a self-contained SVG. PyMuPDF converts its drawing to a PDF page."""
    mu = _pymupdf()
    with mu.open(stream=Path(filename).read_bytes(), filetype="svg") as source:
        pdf_bytes = source.convert_to_pdf()
    return _place_page(ax, pdf_bytes, preview_dpi)


def add_pdf(ax, filename, *, page=0, preview_dpi=160):
    """Load one PDF page, counting from zero. Keep an independent copy in RAM."""
    mu = _pymupdf()
    with mu.open(filename) as source, mu.open() as single:
        if not 0 <= page < len(source):
            raise IndexError(f"Choose a page from 0 to {len(source) - 1}.")
        single.insert_pdf(source, from_page=page, to_page=page)
        pdf_bytes = single.tobytes()
    return _place_page(ax, pdf_bytes, preview_dpi)


def _render_page(pdf_bytes, dpi):
    """Render transparent artwork. PNG decoding handles premultiplied alpha."""
    mu = _pymupdf()
    with mu.open(stream=pdf_bytes, filetype="pdf") as doc:
        pix = doc[0].get_pixmap(dpi=dpi, alpha=True)
        return plt.imread(BytesIO(pix.tobytes("png")), format="png")


class _PageImage(AxesImage):
    """An ordinary preview image that can report its final export position."""

    export_box = None
    capture = False

    def draw(self, renderer):
        if not self.capture:
            return super().draw(renderer)

        # During vector export, leave this rectangle empty. Record its bounds
        # AFTER layout, since the PDF and notebook font metrics can differ.
        # Matplotlib starts at bottom left. PDF placement here uses top left.
        box = self.axes.get_window_extent(renderer)
        top = self.figure.bbox.height
        scale = renderer.points_to_pixels(1)
        self.export_box = np.array(
            [box.x0, top - box.y1, box.x1, top - box.y0]
        ) / scale


def _place_page(ax, pdf_bytes, dpi):
    """Fit a page to an empty axis without stretching the illustration."""
    if ax.has_data():
        raise ValueError("Use an empty panel for a vector illustration.")
    preview = _PageImage(ax, origin="upper", interpolation="antialiased")
    preview.pdf_bytes = pdf_bytes
    preview.set_data(_render_page(pdf_bytes, dpi))
    ax.add_image(preview)

    # Use the page's point dimensions to avoid rounding errors from pixels.
    mu = _pymupdf()
    with mu.open(stream=pdf_bytes, filetype="pdf") as doc:
        width, height = doc[0].rect.width, doc[0].rect.height
    preview.set_extent((0, width, 0, height))
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    return preview


# ---- Export ---------------------------------------------------------------

def _insert_pdf(canvas, panels):
    """Overlay each source page at the position captured by Matplotlib."""
    mu = _pymupdf()
    with mu.open(stream=canvas, filetype="pdf") as doc:
        page = doc[0]
        for panel in panels:
            with mu.open(stream=panel.pdf_bytes, filetype="pdf") as source:
                page.show_pdf_page(mu.Rect(*panel.export_box), source, 0)
        return doc.tobytes(deflate=True)


def _svg_artwork(panel, index):
    """Create a nested SVG viewport with unique IDs for clips and glyphs."""
    mu = _pymupdf()
    with mu.open(stream=panel.pdf_bytes, filetype="pdf") as doc:
        # Outlines keep imported fonts portable. The plot labels stay text.
        node = ET.fromstring(doc[0].get_svg_image(text_as_path=True))

    # Different pages may each define e.g. "clip_1". Rename both the ID and
    # its references, without modifying hex colours such as #111111.
    prefix = f"external_{index}_"
    for element in node.iter():
        for key, value in element.attrib.items():
            if key == "id":
                value = prefix + value
            elif key.split("}")[-1] == "href" and value.startswith("#"):
                value = "#" + prefix + value[1:]
            element.set(key, value.replace("url(#", "url(#" + prefix))

    left, top, right, bottom = panel.export_box
    node.attrib.update(x=str(left), y=str(top), width=str(right - left),
                       height=str(bottom - top))
    return node


def _insert_svg(canvas, panels):
    """Append vector artwork to the Matplotlib SVG, in point coordinates."""
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(canvas)
    for index, panel in enumerate(panels):
        root.append(_svg_artwork(panel, index))
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _export_one(fig, path, panels, dpi, **kwargs):
    """Temporarily swap previews for vector placeholders or high-res pixels."""
    fmt = path.suffix[1:]
    originals = [panel.get_array() for panel in panels]
    buffer = BytesIO()
    try:
        for panel in panels:
            panel.capture = fmt in ("pdf", "svg")
            if not panel.capture:
                panel.set_data(_render_page(panel.pdf_bytes, dpi))

        fig.savefig(buffer, format=fmt, dpi=dpi, **kwargs)
    finally:
        # Even a failed save should leave the notebook preview usable.
        for panel, original in zip(panels, originals):
            panel.capture = False
            panel.set_data(original)

    data = buffer.getvalue()
    if panels and fmt == "pdf":
        data = _insert_pdf(data, panels)
    if panels and fmt == "svg":
        data = _insert_svg(data, panels)
    path.write_bytes(data)


def save_figure(fig, filename, *, formats=None, dpi=600, **kwargs):
    """Save exact-size PDF, SVG and/or PNG files. Return a list of Paths.

    A bare name defaults to PDF. A suffix selects a single format unless
    formats is specified. Existing output files are overwritten.
    Vector panels are overlaid last, so keep annotations outside their boxes.
    Calling fig.savefig directly instead will save the preview pixels.
    """
    path = Path(filename)
    allowed = {"pdf", "svg", "png"}
    suffix = path.suffix[1:].lower()
    if suffix in allowed:
        path = path.with_suffix("")
    if formats is None:
        formats = [suffix if suffix in allowed else "pdf"]
    if isinstance(formats, str):
        formats = [formats]
    formats = [fmt.lower().lstrip(".") for fmt in formats]
    if not formats or not set(formats) <= allowed:
        raise ValueError("Choose one or more of pdf, svg and png.")
    if kwargs.get("bbox_inches") is not None:
        raise ValueError("Cropping would change the requested page size.")

    panels = [im for ax in fig.axes if ax.get_visible()
              for im in ax.images if isinstance(im, _PageImage) and im.get_visible()]
    path.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    # Override notebook styles that silently crop pages to the data.
    with mpl.rc_context({"savefig.bbox": None}):
        for fmt in formats:
            output = path.parent / f"{path.name}.{fmt}"
            _export_one(fig, output, panels, dpi, **kwargs)
            outputs.append(output)
    return outputs


# ---- Standalone example ---------------------------------------------------

def example_figure():
    """Build a one-over-four figure using synthetic data, without reading files."""
    fig, ax = make_figure(["aaaa", "bcde"], height_ratios=[2, 1])

    # Replace this with your overview scan. The shaded areas mark the zooms.
    x = np.linspace(-5, 5, 1500)
    centers = [-3.5, -1.2, 1.1, 3.4]
    y = sum(0.5 * (1 + np.tanh((x - c) / 0.12)) for c in centers)
    ax["a"].plot(x, y, color="#183952")
    ax["a"].set(xlabel="Gate offset (mV)", ylabel="Signal (a.u.)",
                title="Synthetic charge transitions")

    # Each lower panel shows a magnified region of the same trace.
    colors = ["#007C83", "#C7652D", "#7259AC", "#286EB0"]
    for name, center, color in zip("bcde", centers, colors):
        ax["a"].axvspan(center - 0.5, center + 0.5, color=color, alpha=0.16)
        region = np.abs(x - center) <= 0.5
        ax[name].plot(x[region], y[region], color=color)
        ax[name].set_xlabel("Gate offset (mV)")
    ax["b"].set_ylabel("Signal (a.u.)")
    label_panels(ax)
    return fig, ax


if __name__ == "__main__":
    # Importing this module never opens a window or changes your plotting style.
    publication_style()
    example_figure()
    plt.show()
