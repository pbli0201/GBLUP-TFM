"""Within-dataset PCC heatmap and dataset-weighted estimates with confidence intervals."""

import numpy as np
import pandas as pd
from matplotlib.transforms import Bbox
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
from paper import R, G, P, I, S, models, navy, teal, canvas, panel, axes, text, save


def draw(tables, path):
    a = tables[5]
    b = tables[2].loc[tables[2].Weighting == "Dataset"]
    assert len(a) == 80 and len(b) == 16 and not a.duplicated(["Model", "CV", "Species"]).any()
    assert not b.duplicated(["Model", "CV"]).any()
    cols = ["PCC_Mean", "PCC_CI_Lower", "PCC_CI_Upper"]
    assert np.isfinite(b[cols]).all().all()
    order = b[b.CV.eq(R)].sort_values("PCC_Mean", ascending=False).Model.tolist()
    assert set(order) == set(models) and order[0] == P
    means = a.pivot(index="Model", columns=["Species", "CV"], values="PCC_Mean")
    means = means.loc[order, pd.MultiIndex.from_product([S, [R, G]])]
    v = means.to_numpy()
    assert v.shape == (8, 10) and np.isfinite(v).all()
    for j, cv in enumerate((R, G)):
        check = b[b.CV.eq(cv)].set_index("Model").loc[order, "PCC_Mean"]
        np.testing.assert_allclose(v[:, j::2].mean(axis=1), check, atol=1e-12, rtol=0)
    span = np.ptp(v, axis=0)
    assert (span > 0).all()
    relative = (v - v.min(0)) / span
    winners = v == v.max(0)
    assert winners.sum() == 10

    np.testing.assert_allclose(
        a.pivot(index="Model", columns=["Species", "CV"], values="Within_column_relative_PCC")
        .loc[order, means.columns]
        .values,
        relative,
        rtol=0,
        atol=1e-12,
    )
    assert (
        a.pivot(index="Model", columns=["Species", "CV"], values="Column_best")
        .loc[order, means.columns]
        .values
        == winners
    ).all()
    assert a.Figure_Row.tolist() == a.Model.map({m: i + 1 for i, m in enumerate(order)}).tolist()
    fig = canvas(96)
    panel(fig, 1, 11, "a")
    panel(fig, 113.4, 11, "b")
    cmap = LinearSegmentedColormap.from_list(
        "relative", ["#F0F5F9", "#CBDFEE", "#8FBEDB", "#4D91BE", "#165485"]
    )
    best_key = (
        Line2D([], [], ls="none", marker="s", ms=7.7, mew=0, color=cmap(1.0)),
        Line2D([], [], ls="none", marker="o", ms=2.15, mew=0, color="white"),
    )
    key = [
        Line2D([], [], color=navy, marker="o", lw=1.0, ms=4.2, label="Random CV"),
        Line2D(
            [],
            [],
            color=teal,
            mfc="white",
            marker="D",
            lw=1.0,
            ms=3.65,
            mew=0.93,
            label="GRM-grouped CV",
        ),
        best_key,
    ]
    fig.legend(
        handles=key,
        labels=["Random CV", "GRM-grouped CV", "Column best"],
        handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
        loc="center",
        bbox_to_anchor=(0.5, 1 - 4 / fig.h),
        ncol=3,
        fontsize=7.85,
        columnspacing=3.3,
        handlelength=1.75,
        handletextpad=0.62,
    )
    top = 19.6
    height = 60.2
    x = 28.25
    width = 82.65
    ax = axes(fig, x, top, width, height)
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(8, 0)
    mesh = ax.pcolormesh(
        np.arange(11),
        np.arange(9),
        relative,
        vmin=0,
        vmax=1,
        cmap=cmap,
        linewidth=0.47,
        edgecolors="white",
        antialiased=True,
        rasterized=False,
    )
    for j, sp in enumerate(S):
        text(fig, x + width * (j + 0.5) / 5, 11, sp, 6.95, weight="bold")
        for k, cv in enumerate(["Rand", "Grp"]):
            text(fig, x + width * (j * 2 + k + 0.5) / 10, 16.5, cv, 6.85, c=[navy, teal][k])
        if j > 0:
            ax.axvline(j * 2, c="white", lw=2.25)
    for i, mo in enumerate(order):
        text(
            fig,
            x - 1.35,
            top + (i + 0.5) * height / 8,
            mo,
            7.08,
            "right",
            "bold" if mo in [P, I] else "normal",
        )
        for j in range(10):
            rgb = np.array(cmap(relative[i, j])[:3])
            lum = np.dot(
                np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4),
                [0.2126, 0.7152, 0.0722],
            )
            c = "white" if lum < 0.21 else "#0B2133"
            win = winners[i, j]
            if win:
                ax.plot(j + 0.5, i + 0.181, ls="none", marker="o", ms=1.95, mew=0, c=c, zorder=4)
            tx = ax.text(
                j + 0.5,
                i + 0.50,
                f"{v[i,j]:.3f}",
                ha="center",
                va="center",
                fontsize=6.46,
                fontweight="bold" if win else "normal",
                color=c,
                gid="heat-value",
            )
            tx.cellbox = Bbox.from_extents(
                *ax.transData.transform([j + 0.065, i + 0.94]),
                *ax.transData.transform([j + 0.962, i + 0.06]),
            )
    cax = axes(fig, x + 11.6, 84.0, width - 23.2, 2.22)
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.solids.set_rasterized(False)
    cb.solids.set_edgecolor("face")
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.5, width=0.45, pad=1, labelsize=6.35)
    cb.ax.set_xticklabels(["0", "0.5", "1"])
    text(fig, x + width * 0.5, 93.06, "Within-column relative PCC (min → max)", 6.68)
    # Identical axis extents and row order. Each number sits beyond the *interval* tip.
    db = axes(fig, 114.8, top, 63.0, height)
    db.set(xlim=(0.110, 0.450), ylim=(8, 0))
    db.set_yticks([])
    db.spines.left.set_visible(False)
    db.set_xticks([0.15, 0.20, 0.25, 0.30, 0.35, 0.40])
    db.xaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{t:.2f}"))
    db.tick_params(axis="x", labelsize=6.8, pad=2.7, length=2)
    db.set_xlabel("Dataset-weighted mean PCC", fontsize=7.1, labelpad=4)
    rows = np.arange(8) + 0.5
    q = b.set_index(["CV", "Model"])
    for i, mo in enumerate(order):
        db.plot(
            [q.loc[(G, mo), "PCC_Mean"], q.loc[(R, mo), "PCC_Mean"]],
            [i + 0.5] * 2,
            lw=1.38,
            color="#B7C8D3",
            zorder=1,
        )
    for cv, col, mk, side in [(R, navy, "o", 1), (G, teal, "D", -1)]:
        m, lo, hi = q.loc[[(cv, mo) for mo in order], cols].values.T
        assert (lo <= m).all() and (m <= hi).all()
        db.errorbar(
            m,
            rows,
            xerr=np.vstack([m - lo, hi - m]),
            fmt=mk,
            ls="none",
            color=col,
            ecolor=col,
            ms=4.12 if cv == R else 3.73,
            mfc=col if cv == R else "white",
            mec=col,
            mew=0.96,
            elinewidth=0.97,
            capsize=1.96,
            capthick=0.83,
            zorder=3,
        )
        for yy, mu, tip in zip(rows, m, hi if side > 0 else lo):
            db.annotate(
                f"{mu:.3f}",
                xy=(tip, yy),
                xytext=(side * 3.15, 0),
                textcoords="offset points",
                ha="left" if side > 0 else "right",
                va="center",
                color=col,
                fontsize=6.96,
                annotation_clip=False,
            )
    # Include the complete printed labels as well as the confidence interval endpoints.
    fig.canvas.draw()
    axis_box = db.get_window_extent()
    assert len(db.texts) == 2 * len(order)
    for label in db.texts:
        bounds = label.get_window_extent(fig.canvas.get_renderer())
        assert axis_box.x0 < bounds.x0 < bounds.x1 < axis_box.x1, label.get_text()
    # Keep guide lines clear of interval labels.
    for tick in db.get_xticks()[1:-1]:
        px = db.transData.transform((tick, 0))[0]
        if all(
            not (box.x0 - 2 < px < box.x1 + 2) for box in (t.get_window_extent() for t in db.texts)
        ):
            db.axvline(tick, color="#D6E2EA", lw=0.45, zorder=0.25)
    np.testing.assert_allclose(
        ax.transData.transform(np.c_[rows, rows])[:, 1],
        db.transData.transform(np.c_[rows, rows])[:, 1],
        atol=1e-9,
        rtol=0,
    )
    return save(fig, 2, path)
