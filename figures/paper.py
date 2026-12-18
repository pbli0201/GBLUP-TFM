"""Drawing primitives and geometry checks for the genomic prediction figures."""

import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

R, G = "Random 5-fold CV", "GRM-grouped 5-fold CV"
B, GB, LG, SV, U, V, P, I = (
    "GBLUP",
    "GBoost",
    "LightGBM",
    "RBF-SVR",
    "TabPFN-3.5",
    "TabICLv2",
    "GBLUP-TabPFN-3.5",
    "GBLUP-TabICLv2",
)
models = [B, SV, GB, LG, U, V, P, I]
S = ["Soybean", "Pig", "Spruce", "Huaxi cattle", "Chicken"]


def read_tables(root):
    """Read the tabulated measurements used by the figures, with round-trip precision."""
    tables = {}
    for n, rows in {1: 6, 2: 32, 3: 44, 4: 352, 5: 80, 6: 280, 9: 540, 15: 1760}.items():
        paths = list(root.glob(f"supplementary_tableS{n}_*.csv"))
        if len(paths) != 1:
            raise ValueError(f"Expected one Table S{n} CSV in {root}")
        data = pd.read_csv(
            paths[0], encoding="utf-8-sig", float_precision="round_trip", na_values=["—"]
        )
        if len(data) != rows:
            raise ValueError(f"Expected {rows} rows for Table S{n}")
        tables[n] = data
    for n in (2, 4, 5, 6, 15):
        observed = set(tables[n].Model)
        if n == 6:
            observed.update(tables[n].Reference)
        assert observed == set(models)
        assert set(tables[n].CV) == {R, G}
    return tables


def trait_names(tables):
    traits = {
        sp: tables[1].loc[tables[1].Species == sp, "Trait_Names"].item().split(", ") for sp in S
    }
    assert [len(traits[sp]) for sp in S] == [3, 5, 3, 4, 7]
    for sp, names in traits.items():
        for cv in (R, G):
            subset = tables[3].loc[(tables[3].Species == sp) & (tables[3].CV == cv)]
            assert sorted(subset.Trait) == sorted(names)
    return traits


ink = "#11293C"
navy = "#175C9A"
blue = "#367CB4"
teal = "#058273"
purple = "#8255A4"
gray = "#597383"
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7,
    "text.color": ink,
    "axes.labelcolor": ink,
    "axes.linewidth": 0.58,
    "axes.edgecolor": "#506A79",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 6.8,
    "ytick.labelsize": 6.8,
    "xtick.color": ink,
    "ytick.color": ink,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.width": 0.58,
    "ytick.major.width": 0.58,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "GBLUP-TFM8",
    "savefig.facecolor": "white",
}
# Retain the 180-unit horizontal layout grid while exporting a 178 mm page.
WIDTH_MM = 178


def canvas(h):
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, h / 25.4), dpi=300)
    fig.h = h
    return fig


def text(fig, x, y, word, size=7, ha="center", weight="normal", c=ink, **kwargs):
    return fig.text(
        x / 180,
        1 - y / fig.h,
        word,
        ha=ha,
        va="center",
        fontsize=size,
        color=c,
        fontweight=weight,
        **kwargs,
    )


def panel(fig, x, y, k):
    return text(fig, x, y, k, 10.8, "left", "bold")


def axes(fig, x, y, w, h):
    return fig.add_axes([x / 180, 1 - (y + h) / fig.h, w / 180, h / fig.h])


def geometry(fig, n):
    from matplotlib.container import ErrorbarContainer
    from matplotlib.collections import QuadMesh
    from matplotlib.patches import FancyArrowPatch

    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    bb = fig.bbox
    texts = []
    clipped = []
    overlaps = []
    for tx in fig.findobj(mpl.text.Text):
        label = tx.get_text().strip()
        if not label or not tx.get_visible():
            continue
        b = tx.get_window_extent(rend)
        if b.width == 0 or b.height == 0:
            continue
        assert not any(0x4E00 <= ord(c) <= 0x9FFF for c in label), label
        if not (bb.contains(*b.p0) and bb.contains(*b.p1)):
            clipped.append(("text", label))
        for other, prev in texts:
            if b.overlaps(prev):
                overlaps.append((label, other.get_text()))
        texts.append((tx, b))
    bars = 0
    heats = 0
    cbars = 0
    cells = 0
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        ab = ax.get_window_extent(rend)
        assert bb.contains(*ab.p0) and bb.contains(*ab.p1)

        def within(xy, rx=0, ry=0):
            points = ax.transData.transform(xy)
            assert np.isfinite(points).all()
            if (
                points[:, 0].min() - rx < ab.x0 - 0.01
                or points[:, 0].max() + rx > ab.x1 + 0.01
                or points[:, 1].min() - ry < ab.y0 - 0.01
                or points[:, 1].max() + ry > ab.y1 + 0.01
            ):
                clipped.append(("data", ax.get_label(), np.asarray(xy).tolist()))

        for item in ax.containers:
            if not isinstance(item, ErrorbarContainer):
                continue
            _, caps, whiskers = item.lines
            cap = (
                max([c.get_markersize() / 2 + c.get_markeredgewidth() / 2 for c in caps] + [0])
                * fig.dpi
                / 72
            )
            for line in whiskers:
                for seg in line.get_segments():
                    assert seg.shape == (2, 2)
                    thick = max(line.get_linewidths()) / 2 * fig.dpi / 72
                    within(seg, cap if item.has_yerr else thick, cap if item.has_xerr else thick)
                    bars += 1
        for ln in ax.lines:
            if not ln.get_visible() or ln.get_marker() in ("None", "none", "", None, " ", "|", "_"):
                continue
            if ln.get_transform() != ax.transData:
                continue
            size = (ln.get_markersize() + ln.get_markeredgewidth()) * fig.dpi / 144.0
            within(ln.get_xydata(), size, size)
        for patch in ax.patches:
            if isinstance(patch, FancyArrowPatch):
                rect = patch.get_window_extent(rend)
                if not (ab.contains(*rect.p0) and ab.contains(*rect.p1)):
                    clipped.append(("arrow", ax.get_label()))
        if hasattr(ax, "_colorbar"):
            continue
        for mesh in ax.collections:
            if isinstance(mesh, QuadMesh):
                heats += 1
                assert mesh.colorbar is not None and mesh.colorbar.ax.get_visible()
                cbars += 1
        for tx in ax.texts:
            if tx.get_gid() == "heat-value":
                rect = tx.get_window_extent(rend)
                assert tx.cellbox.contains(*rect.p0) and tx.cellbox.contains(
                    *rect.p1
                ), tx.get_text()
                cells += 1
    assert (heats, cbars, cells) == ((1, 1, 80) if n == 2 else (0, 0, 0))
    info = dict(
        width_mm=WIDTH_MM,
        height_mm=fig.h,
        text_count=len(texts),
        overlaps=len(overlaps),
        clipped=len(clipped),
        errorbars=bars,
        heatmaps=heats,
        colorbars=cbars,
        heat_labels=cells,
        min_font_pt=min(t.get_fontsize() for t, b in texts),
    )
    if overlaps or clipped:
        raise ValueError((overlaps[:8], clipped[:6]))
    assert info["min_font_pt"] >= 6
    return info


def save(fig, n, path):
    info = geometry(fig, n)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".svg"))
    fig.savefig(path.with_suffix(".png"), dpi=600)
    if n != "S1":
        with Image.open(path.with_suffix(".png")) as src:
            src.convert("RGB").save(
                path.with_suffix(".tiff"), dpi=(600, 600), compression="tiff_lzw"
            )
    plt.close(fig)
    return info
