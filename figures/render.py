"""Render the four main figures and supplementary figure from the supplementary tables."""

import argparse
import re
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree as ET

import matplotlib as mpl

mpl.use("Agg")
import pandas as pd
from PIL import Image
from pypdf import PdfReader, PdfWriter

import draw_figure1, draw_figure2, draw_figure3, draw_figure4, draw_figs1
from paper import STYLE, S, read_tables


NAMES = [
    "Figure1_Combining_Genomic_Prediction_with_Frozen_Tabular_Foundation_Models",
    "Figure2_Prediction_Accuracy_Across_Eight_Models_in_Five_Datasets",
    "Figure3_Paired_Differences_in_Prediction_Accuracy_by_Trait_and_Reference_Model",
    "Figure4_Coupling_Weights_Dimensionality_Sensitivity_and_Probabilistic_Calibration",
    "supplementary_figureS1_Top_Quantile_Individual_Selection_Overlap_Across_Eight_Models",
]


def preflight(i, base, geo):
    doc = PdfReader(base.with_suffix(".pdf"))
    assert len(doc.pages) == 1
    pg = doc.pages[0]
    visible = pg.extract_text()
    assert not pg.images
    fonts = pg["/Resources"]["/Font"].get_object()
    assert all(f.get_object()["/Subtype"] != "/Type3" for f in fonts.values())
    assert geo["overlaps"] == geo["clipped"] == 0 and geo["width_mm"] == 178
    assert geo["heatmaps"] == geo["colorbars"] == int(i == 1)
    assert geo["errorbars"] == [0, 16, 156, 124, 140][i]
    width, height = map(float, (pg.mediabox.width, pg.mediabox.height))
    assert (
        max(abs(width * 25.4 / 72 - geo["width_mm"]), abs(height * 25.4 / 72 - geo["height_mm"]))
        < 0.01
    )
    svg = ET.parse(base.with_suffix(".svg"))
    assert not svg.findall(".//{*}image")
    strings = ["".join(el.itertext()).strip() for el in svg.findall(".//{*}text")]
    assert len(strings) >= geo["text_count"]
    if i == 0:
        xml = base.with_suffix(".svg").read_text(encoding="utf8")
        assert r"y=X\beta+Zu+\varepsilon" in xml and "Folds" in strings
        assert "y=Xβ+Zu+ε" in re.sub(r"\s+", "", visible)
        assert visible.count("\u0303") == xml.count("\u02dc") == 4
        for sub in ("T", "Q"):
            assert xml.count(r"\tilde{X}_" + sub) == 2
    else:
        assert all(n in " ".join(strings) for n in S)
    for ext in [".png"] if i == 4 else [".png", ".tiff"]:
        with Image.open(base.with_suffix(ext)) as im:
            assert all(abs(x - 600) < 0.15 for x in im.info["dpi"])
            assert (
                abs(width / 72 * 600 - im.width) < 1.1 and abs(height / 72 * 600 - im.height) < 1.1
            )
            pixels = im.size
            im.verify()
    label = f"Figure {i+1}" if i < 4 else "Fig. S1"
    return dict(
        figure=label,
        **geo,
        width_px=pixels[0],
        height_px=pixels[1],
        dpi=600,
        svg_text_elements=len(strings),
        pdf_raster_images=len(pg.images),
    )


def assemble(files, target):
    writer = PdfWriter()
    for i, fp in enumerate(files):
        writer.add_page(PdfReader(fp).pages[0])
        writer.add_outline_item(title=f"Figure {i+1}", page_number=i)
    writer.add_metadata({"/Title": "GBLUP-TFM | Figures 1–4"})
    buf = BytesIO()
    writer.write(buf)
    pages = PdfReader(BytesIO(buf.getvalue())).pages
    assert len(pages) == 4
    for source, page in zip(files, pages, strict=True):
        orig = PdfReader(source).pages[0]
        assert orig.get_contents().get_data() == page.get_contents().get_data()
        assert orig.extract_text() == page.extract_text() and not page.images
    target.write_bytes(buf.getvalue())


def main():
    if not __debug__:
        raise RuntimeError("Rendering requires Python assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tables",
        type=Path,
        required=True,
        help="Directory containing the fifteen supplementary CSV files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for the artwork and geometry report",
    )
    args = parser.parse_args()
    tables = read_tables(args.tables)
    args.output.mkdir(parents=True, exist_ok=False)
    main_dir = args.output / "main_figures"
    supp_dir = args.output / "supplementary_figures"
    main_dir.mkdir()
    supp_dir.mkdir()
    summary = []
    modules = [draw_figure1, draw_figure2, draw_figure3, draw_figure4, draw_figs1]
    for i, module in enumerate(modules):
        dest = (main_dir if i < 4 else supp_dir) / NAMES[i]
        with mpl.rc_context(rc=STYLE if i else {}):
            geo = module.draw(tables, dest) if i else module.draw(dest)
        summary.append(preflight(i, dest, geo))
    assemble(
        [(main_dir / name).with_suffix(".pdf") for name in NAMES[:4]],
        main_dir / "Main_Figures_Combined.pdf",
    )
    frame = pd.DataFrame(summary)
    frame.to_csv(args.output / "render_validation.csv", index=False, encoding="utf-8-sig")
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
