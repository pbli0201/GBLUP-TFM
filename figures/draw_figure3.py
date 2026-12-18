"""Paired contrasts under both validation schemes."""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from paper import (
    R,
    G,
    B,
    SV,
    GB,
    LG,
    U,
    V,
    P,
    I,
    S,
    navy,
    teal,
    gray,
    canvas,
    axes,
    text,
    panel,
    save,
    trait_names,
)


def draw(tables, path):
    traits = trait_names(tables)
    fig = canvas(199)
    styles = [(R, navy, "o", -0.168), (G, teal, "D", 0.168)]
    legend = [
        Line2D(
            [],
            [],
            color=c,
            lw=0.95,
            marker=m,
            ms=3.7 if cv == R else 3.3,
            mew=0.85,
            mfc=c if cv == R else "white",
            label="Random CV" if cv == R else "GRM-grouped CV",
        )
        for cv, c, m, o in styles
    ]
    legend.append(Line2D([], [], lw=0.77, ls="--", color="#506879", label="No difference"))
    fig.legend(
        handles=legend,
        loc="center",
        bbox_to_anchor=(0.56, 1 - 3.4 / fig.h),
        ncol=3,
        handlelength=1.95,
        fontsize=7.6,
        columnspacing=3.6,
    )
    trait_order = [(sp, t) for sp in S for t in traits[sp]]
    shown = [P, I, SV]

    tr = tables[4].loc[tables[4].Model.isin(shown)].copy()
    assert len(tr) == 132 and not tr.duplicated(["CV", "Model", "Species", "Trait"]).any()
    by_fold = tables[15].pivot(
        index=["CV", "Species", "Trait", "Fold"], columns="Model", values="PCC"
    )
    assert np.isfinite(by_fold.values).all()
    paired = by_fold[shown].sub(by_fold[B], axis=0).groupby(level=[0, 1, 2]).mean().stack()
    stored = tr.set_index(["CV", "Species", "Trait", "Model"]).Delta_PCC_Mean
    np.testing.assert_allclose(stored.loc[paired.index], paired, atol=1e-12, rtol=0)
    counts = []
    for mo in shown:
        for cv in (R, G):
            part = tr.loc[tr.Model.eq(mo) & tr.CV.eq(cv)]
            eps = part.Margin.unique().item()
            diff = part.Delta_PCC_Mean
            assert np.isfinite(eps) and eps >= 0 and np.isfinite(diff).all()
            assert len(part) == len(trait_order)
            outcome = np.select([diff > eps, diff < -eps], ["Win", "Loss"], "Tie")
            assert (part.Outcome == outcome).all()
            counts.append([mo, cv, *[int((outcome == o).sum()) for o in ["Win", "Tie", "Loss"]]])
    summary = pd.DataFrame(counts, columns=["Model", "CV", "Wins", "Ties", "Losses"])
    refs = [B, SV, GB, LG, U, V]
    d = tables[6]
    d = d.loc[d.Metric.eq("PCC") & d.Model.isin([P, I]) & d.Reference.isin(refs)]
    assert len(d) == 24 and not d.duplicated(["CV", "Model", "Reference"]).any()
    means = tables[2].query("Weighting=='Dataset'").set_index(["Model", "CV"]).PCC_Mean
    for r in d.itertuples():
        assert (
            abs(means[r.Model, r.CV] - means[r.Reference, r.CV] - r.Species_Mean_Difference) < 1e-12
        )
    rows = np.arange(22, dtype=float)
    spans = []
    start = 0
    for i, sp in enumerate(S):
        end = start + len(traits[sp])
        rows[start:end] += 0.57 * i
        spans.append((rows[start] - 0.5, rows[end - 1] + 0.5))
        start = end

    def xfmt(x, i):
        return f"{x:.2f}".replace("-", "−") if abs(x) > 1e-7 else "0"

    def base(x, y, w, h, limits, ticks, yy):
        ax = axes(fig, x, y, w, h)
        ax.set_xlim(*limits)
        ax.set_ylim(yy[-1] + 0.54, -0.54)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(FuncFormatter(xfmt))
        ax.tick_params(axis="x", labelsize=6.7, pad=2.1)
        ax.set_yticks([])
        ax.spines.left.set_visible(False)
        ax.axvline(0, ls=(0, (2.5, 2.1)), lw=0.66, c="#566E80", zorder=1)
        for v in ticks:
            if v:
                ax.axvline(v, c="#CDDCE3", lw=0.38, zorder=0.6)
        return ax

    def forest(ax, yy, cv, c, m, off, vals):
        a, lo, hi = vals.T
        assert np.isfinite(vals).all()
        assert np.all(lo <= a) and np.all(a <= hi)
        assert lo.min() > ax.get_xlim()[0] and hi.max() < ax.get_xlim()[1]
        ax.errorbar(
            a,
            yy + off,
            xerr=[a - lo, hi - a],
            fmt=m,
            ls="none",
            color=c,
            mfc=c if cv == R else "white",
            mec=c,
            ms=2.95 if cv == R else 2.70,
            mew=0.71,
            elinewidth=0.82,
            capsize=1.1,
            capthick=0.67,
            zorder=3,
        )

    top = 18.2
    height = 108.8

    def extent(ax, y0, y1, col):
        ax.axhspan(y0, y1, fc=col, ec="none", zorder=0.1)

    def ordinate(yy):
        return top + height * (yy + 0.54) / (rows[-1] + 1.08)

    for i, (lo, hi) in enumerate(spans):
        y1, y2 = ordinate(lo), ordinate(hi)
        c = ["#286599", "#097D70", "#765493", "#286599", "#097D70"][i]
        fig.add_artist(
            Rectangle(
                (0.9 / 180, 1 - y2 / fig.h),
                0.61 / 180,
                (y2 - y1) / fig.h,
                transform=fig.transFigure,
                fc=c,
                lw=0,
            )
        )
        text(fig, 3.1, (y1 + y2) / 2, S[i], 6.9, "left", "bold", c=c, linespacing=1.12)
    for row, (sp, t) in zip(rows, trait_order):
        text(fig, 28.5, ordinate(row), t, 6.58, "right")
    text(fig, 3.1, 13.7, "Dataset", 6.8, "left", weight="bold")
    text(fig, 25.7, 13.7, "Trait", 6.8, "right", weight="bold")
    for j, mo in enumerate(shown):
        x = 31 + j * 50.8
        w = 45.85
        panel(fig, x, 9.7, "abc"[j])
        text(fig, x + w / 2, 10, mo, 7.45, weight="bold")
        cnt = summary.loc[summary.CV.eq(R) & summary.Model.eq(mo)].iloc[0]
        text(
            fig, x + w / 2, 14.1, f"Random: {cnt.Wins}+ / {cnt.Ties}= / {cnt.Losses}−", 6.72, c=navy
        )
        ax = base(x, top, w, height, (-0.105, 0.165), [-0.10, -0.05, 0, 0.05, 0.10, 0.15], rows)
        for k, (lo, hi) in enumerate(spans):
            extent(ax, lo, hi, ["#F2F7FB", "#F1F9F7", "#F7F5FA", "#F2F7FB", "#F1F9F7"][k])
        for cv, c, m, off in styles:
            q = (
                tr.loc[(tr.Model == mo) & (tr.CV == cv)]
                .set_index(["Species", "Trait"])
                .loc[trait_order]
            )
            forest(
                ax,
                rows,
                cv,
                c,
                m,
                off,
                q[["Delta_PCC_Mean", "Delta_PCC_CI_Lower", "Delta_PCC_CI_Upper"]].to_numpy(),
            )
    text(fig, 104.6, 135.2, "ΔPCC relative to GBLUP", 7.6)
    top = 148.2
    height = 38
    idx = np.arange(6)
    text(fig, 3.1, 143.6, "Reference", 6.85, "left", weight="bold")
    for i, mo in enumerate(refs):
        text(fig, 28.5, top + height * (i + 0.54) / 6.08, mo, 6.95, "right")
    for j, mo in enumerate([P, I]):
        x = 31 + 76.05 * j
        w = 49.7
        panel(fig, x, 143.3, "de"[j])
        text(fig, x + w / 2, 143.6, mo, 7.5, weight="bold")
        ax = base(x, top, w, height, (-0.013, 0.09), [0, 0.02, 0.04, 0.06, 0.08], idx)
        for i in (0, 2, 4):
            extent(ax, i - 0.5, i + 0.5, "#EEF5F8")
        for row in idx:
            y = top + height * (row + 0.54) / (idx[-1] + 1.08)
            text(fig, x + w + 11.16, y, "/", 6.65, c=gray)
        for cv, c, m, off in styles:
            q = d.loc[d.Model.eq(mo) & d.CV.eq(cv)].set_index("Reference").loc[refs]
            forest(
                ax,
                idx,
                cv,
                c,
                m,
                off,
                q[["Species_Mean_Difference", "Species_CI_Lower", "Species_CI_Upper"]].to_numpy(),
            )
            cx = x + w + (6.1 if cv == R else 16.2)
            text(fig, cx, 143.6, "Rand" if cv == R else "Grp", 6.3, c=c, weight="bold")
            for row, value in enumerate(q.Species_Mean_Difference):
                y = top + height * (row + 0.54) / (idx[-1] + 1.08)
                label = f"{value:+.3f}".replace("-", "−") if round(value, 3) else "0.000"
                text(fig, cx, y, label, 6.88, c=c)
    text(fig, 104.5, 195.1, "ΔPCC relative to each reference", 7.6)
    return save(fig, 3, path)
