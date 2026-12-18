"""Paired changes in top-quantile selection overlap."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from paper import R, G, S, B, P, I, navy, teal, models, canvas, text, axes, panel, save, trait_names


def draw(tables, path):
    # Each fold contributes a proportion Hits / K. Pair with GBLUP within that fold
    # before averaging by trait. The plotted whiskers span one across-trait SD.
    traits = trait_names(tables)
    d = tables[15]
    keys = ["CV", "Species", "Trait", "Fold"]
    assert set(d.Model) == set(models) and set(d.CV) == {R, G}
    assert len(d) == 1760 and not d.duplicated(keys + ["Model"]).any()
    assert d.groupby(keys).size().eq(len(models)).all()
    assert all(set(d.loc[d.Species == sp, "Trait"]) == set(traits[sp]) for sp in S)
    assert d.groupby(keys[:-1] + ["Model"]).Fold.nunique().eq(5).all()
    ref = tables[4].set_index(keys[:-1] + ["Model"]).sort_index()
    assert ref.index.is_unique and len(ref) == 352
    r = tables[2]
    rank = r.loc[(r.CV == R) & (r.Weighting == "Dataset")].sort_values("PCC_Mean", ascending=False)
    assert rank.Model.is_unique and set(rank.Model) == set(models)
    order = rank.loc[rank.Model != B, "Model"].tolist()
    records = []
    for pct in (10, 20):
        fld = "Top" + str(pct)
        k = d["K" + str(pct)]
        assert k.gt(0).all() and np.isfinite(d[fld]).all()
        assert (k == np.ceil(d.N_Test * pct / 100)).all()
        np.testing.assert_allclose(d[fld], d["Hits" + str(pct)] / k, atol=1e-13, rtol=0)
        wide = d.pivot(index=keys, columns="Model", values=fld)
        assert np.isfinite(wide.values).all()
        paired = 100 * wide[order].sub(wide[B], axis=0)
        per_trait = paired.groupby(level=keys[:-1]).mean()
        independent = ref[fld + "_Mean"].unstack()
        check = 100 * independent[order].sub(independent[B], axis=0)
        assert (per_trait.index == check.index).all()
        np.testing.assert_allclose(per_trait, check, atol=1e-12, rtol=0)
        for cv in (R, G):
            for sp in S:
                t = per_trait.loc[(cv, sp), order]
                assert len(t) == len(traits[sp])
                for m in order:
                    records.append([pct, cv, sp, m, B, t[m].mean(), t[m].std(ddof=1), len(t)])
    out = pd.DataFrame(
        records,
        columns=[
            "Top_percent",
            "CV",
            "Species",
            "Model",
            "Reference",
            "Mean_pp",
            "SD_pp",
            "Traits",
        ],
    )
    assert len(out) == 140 and np.isfinite(out[["Mean_pp", "SD_pp"]]).all().all()
    for pct in (10, 20):
        given = tables[5].set_index(["CV", "Species", "Model"])
        values = out.loc[out.Top_percent == pct].set_index(["CV", "Species", "Model"])
        cols = [f"Delta_Top{pct}_pp_{name}" for name in ("Mean", "SD")]
        np.testing.assert_allclose(
            given.loc[values.index, cols].values,
            values[["Mean_pp", "SD_pp"]].values,
            rtol=0,
            atol=1e-12,
        )

    # One common horizontal scale keeps all five datasets and both fractions comparable.
    fig = canvas(209)
    styles = [(R, navy, "o", -0.175), (G, teal, "D", 0.175)]
    handles = [
        Line2D(
            [],
            [],
            color=c,
            lw=0.9,
            marker=m,
            mew=0.8,
            ms=3.65 if cv == R else 3.28,
            mfc=c if cv == R else "white",
            label="Random CV" if cv == R else "GRM-grouped CV",
        )
        for cv, c, m, offset in styles
    ]
    handles.append(Line2D([], [], ls=(0, (2.6, 2)), lw=0.72, color="#566E80", label="GBLUP (0)"))
    fig.legend(
        handles=handles,
        ncol=3,
        loc="center",
        bbox_to_anchor=(0.53, 1 - 3.4 / fig.h),
        handlelength=1.95,
        columnspacing=3.55,
        fontsize=7.6,
    )
    top = 20.6
    height = fig.h - top - 11.7
    pitch = len(order) + 0.6
    rows = np.array([j * pitch + i for j in range(len(S)) for i in range(len(order))])
    indices = [(sp, m) for sp in S for m in order]

    def ypos(y):
        return top + height * (y + 0.56) / (rows[-1] + 1.12)

    text(fig, 3, 10.4, "Dataset", 7.15, "left", "bold")
    text(fig, 35.2, 10.4, "Model", 7.15, "center", "bold")
    fills = ["#F2F7FB", "#F1F9F7", "#F7F5FA", "#F2F7FB", "#F1F9F7"]
    accents = ["#286599", "#097D70", "#765493", "#286599", "#097D70"]
    for j, name in enumerate(S):
        a = ypos(j * pitch - 0.5)
        b = ypos(j * pitch + len(order) - 0.5)
        fig.add_artist(
            Rectangle(
                (0.9 / 180, 1 - b / fig.h),
                0.62 / 180,
                (b - a) / fig.h,
                transform=fig.transFigure,
                fc=accents[j],
                ec="none",
            )
        )
        text(fig, 3, (a + b) / 2, name, 7.12, "left", "bold", c=accents[j])
    for y, (_, m) in zip(rows, indices):
        text(fig, 44.8, ypos(y), m, 6.86, "right", "bold" if m in (P, I) else "normal")
    xmin = np.floor((out.Mean_pp - out.SD_pp).min() - 1)
    xmax = np.ceil((out.Mean_pp + out.SD_pp).max() + 1)
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 4, 5, 10], integer=True).tick_values(xmin, xmax)
    ticks = ticks[(ticks >= xmin) & (ticks <= xmax)]
    for k, pct in enumerate([10, 20]):
        left = 47.7 + 68 * k
        width = 61.9
        panel(fig, left, 10.15, "ab"[k])
        text(fig, left + width / 2, 10.4, f"Top {pct}%", 7.8, weight="bold")
        ax = axes(fig, left, top, width, height)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(rows[-1] + 0.56, -0.56)
        ax.set_yticks([])
        ax.spines.left.set_visible(False)
        ax.set_xticks(ticks)
        ax.tick_params(axis="x", labelsize=6.8, pad=2.2, top=True, labeltop=True)
        for j, fc in enumerate(fills):
            ax.axhspan(j * pitch - 0.5, j * pitch + len(order) - 0.5, fc=fc, ec="none", zorder=0.1)
        for tick in ticks:
            if tick:
                ax.axvline(tick, c="#CDDBE2", lw=0.4, zorder=0.5)
        ax.axvline(0, c="#566E80", ls=(0, (2.6, 2)), lw=0.72, zorder=1)
        for cv, col, marker, offset in styles:
            block = (
                out.loc[(out.CV == cv) & (out.Top_percent == pct)]
                .set_index(["Species", "Model"])
                .loc[indices]
            )
            means = block.Mean_pp.to_numpy()
            sd = block.SD_pp.to_numpy()
            assert (means - sd).min() > xmin and (means + sd).max() < xmax
            ax.errorbar(
                means,
                rows + offset,
                xerr=sd,
                fmt=marker,
                ls="none",
                mec=col,
                color=col,
                mfc=col if cv == R else "white",
                ms=3.02 if cv == R else 2.73,
                mew=0.73,
                elinewidth=0.8,
                capsize=1.16,
                capthick=0.7,
                zorder=3,
            )
    text(
        fig,
        112.65,
        fig.h - 3.2,
        "Change in selection overlap relative to GBLUP (percentage points)",
        7.6,
    )
    return save(fig, "S1", path)
