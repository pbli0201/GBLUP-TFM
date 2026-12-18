"""Coupling weights, PC sensitivity, interval coverage and probabilistic scores."""

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FuncFormatter
from paper import B, U, V, P, I, S, R, G, purple, teal, navy, ink, axes, canvas, text, panel, save


def draw(tables, path):
    fig = canvas(219)

    def legend(y, handles, size=7.1, sep=2.5, center=90):
        fig.legend(
            handles=handles,
            ncol=len(handles),
            loc="center",
            bbox_to_anchor=(center / 180, 1 - y / fig.h),
            fontsize=size,
            columnspacing=sep,
            handletextpad=0.65,
            handlelength=1.55,
        )

    panel(fig, 1, 3.5, "a")
    legend(
        3.5,
        [
            Line2D([], [], ls="none", color=c, mfc=fc, mew=0.9, marker=mk, ms=4.25, label=lab)
            for c, fc, mk, lab in [
                (navy, navy, "o", "Random CV"),
                (teal, "white", "D", "GRM-grouped CV"),
            ]
        ],
        7.6,
    )
    cols = ["Weight_" + P + "_Mean", "Weight_" + I + "_Mean", "Top5_Median"]
    gdata = tables[3]
    assert not gdata.duplicated(["Species", "Trait", "CV"]).any()
    ctx = gdata.groupby(["Species", "CV"])[cols].mean().reset_index()
    for cv, prefix in [(R, "Random_"), (G, "Grouped_")]:
        given = tables[1].set_index("Species").loc[S, [prefix + c for c in cols]]
        calc = ctx.loc[ctx.CV == cv].set_index("Species").loc[S, cols]
        np.testing.assert_allclose(given.values, calc.values, rtol=0, atol=1e-12)
    # Labels are anchored at measured endpoints. Offsets are typographic points.
    for k, mo in enumerate([P, I]):
        left = 13.3 + 88.3 * k
        ax = axes(fig, left, 11.65, 73.9, 33.2)
        text(fig, left + 36.95, 8.35, mo, 7.55, weight="bold")
        ax.set(xlim=(0.08, 0.56), ylim=(0, 1.05))
        ax.set_xticks(np.arange(0.1, 0.51, 0.1))
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_xlabel("Top-5 GRM relatedness", labelpad=2.5)
        ax.set_ylabel("Coupling weight $w$", labelpad=2.2)
        ax.tick_params(axis="both", labelsize=6.65, pad=2)
        ax.grid(axis="y", color="#E3EBEE", lw=0.48)
        ax.set_axisbelow(True)
        for j, sp in enumerate(S):
            part = ctx.loc[ctx.Species.eq(sp)].set_index("CV").loc[[R, G]]
            start, end = part[["Top5_Median", cols[k]]].values
            assert end[0] < start[0]
            crossing = k == 1 and j == 2
            ax.add_patch(
                FancyArrowPatch(
                    start,
                    end,
                    shrinkA=2.3,
                    shrinkB=3.35,
                    connectionstyle="arc3,rad=-0.145" if crossing else "arc3",
                    arrowstyle="-|>",
                    mutation_scale=7.8,
                    lw=1.03,
                    fc="#44697F",
                    ec="#44697F",
                    zorder=2,
                )
            )
            ax.plot(*start, marker="o", ms=3.8, mec=navy, mfc=navy, mew=0.65, ls="none", zorder=3)
            ax.plot(*end, marker="D", ms=4.15, mec=teal, mfc="white", mew=0.92, ls="none", zorder=4)
            dx, dy, ha = [
                (-5, 0, "right"),
                (6, -3, "left"),
                (-2, 7.3, "right"),
                (-5, 5.1, "right"),
                (6, 0, "left"),
            ][j]
            if k == 1 and j == 0:
                dx, dy, ha = -3, 6.3, "right"
            if k == 1 and j == 2:
                dx, dy, ha = 1, 6.7, "right"
            if k == 1 and j == 3:
                dx, dy, ha = -6.8, 6.0, "right"
            ax.annotate(
                S[j],
                start,
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                color=ink,
                fontsize=6.77,
            )
    # A dataset has the same scale in both rows, and both learners are paired with their coupled versions.
    z = tables[9].query("Unit=='folds'")
    summaries = tables[9].query("Unit=='traits'").set_index(["Species", "Model", "PCs"])
    assert len(summaries) == 100 and summaries.index.is_unique
    assert z.CV.unique().tolist() == [R]
    pcs = sorted(z.PCs.unique())
    assert pcs == [16, 32, 64, 128, 256] and len(z) == 440 and z.Delta_PCC_vs_128_Mean.notna().all()
    yrows = [(63.25, "b", [U, P]), (96.55, "c", [V, I])]
    lims = [(-0.32, 0.04), (-0.06, 0.02), (-0.026, 0.012), (-0.055, 0.013), (-0.10, 0.03)]

    for row, (y, lt, ms) in enumerate(yrows):
        panel(fig, 1, y - 6.45, lt)
        legend(
            y - 6.45,
            [
                Line2D([], [], marker="o", color=purple, mfc="white", ms=3.4, lw=1.0, label=ms[0]),
                Line2D([], [], marker="D", color=teal, mfc=teal, ms=3.0, lw=1.0, label=ms[1]),
            ],
            7.1,
        )
        for j, sp in enumerate(S):
            x = 14.2 + j * 34.55
            ax = axes(fig, x, y, 25.2, 19.45)
            a, b = lims[j]
            ax.set_ylim(a, b)
            ax.set_xlim(-0.30, 4.30)
            ax.set_xticks(range(5), pcs, fontsize=6.2)
            ax.set_yticks(
                [
                    np.array([-0.3, -0.2, -0.1, 0]),
                    [-0.06, -0.04, -0.02, 0, 0.02],
                    [-0.02, -0.01, 0, 0.01],
                    [-0.04, -0.02, 0],
                    [-0.1, -0.05, 0],
                ][j]
            )
            ax.yaxis.set_major_formatter(
                FuncFormatter(
                    lambda val, pos: (
                        ("%.3f" % val).rstrip("0").rstrip(".").replace("-", "−")
                        if abs(val) > 1e-6
                        else "0"
                    )
                )
            )
            ax.tick_params(axis="both", pad=1.65, length=1.6, labelsize=6.05)
            if j == 0:
                ax.set_ylabel("ΔPCC", labelpad=1.65)
            text(fig, x + 12.60, y - 2.0, S[j], 6.65)
            ax.axhline(0, c="#758B97", lw=0.52, ls=(0, (3, 2)))
            curves = []
            for k, (mo, col, sym) in enumerate(zip(ms, [purple, teal], ["o", "D"])):
                dat = z[(z.Species == sp) & (z.Model == mo)].groupby("PCs").Delta_PCC_vs_128_Mean
                mn = dat.mean().loc[pcs].values
                sd = dat.std().loc[pcs].values
                assert (mn - sd).min() > a and (mn + sd).max() < b
                xp = np.arange(5, dtype=float) + (k - 0.5) * 0.191
                curves.append((xp, mn))
                ax.errorbar(
                    xp,
                    mn,
                    yerr=sd,
                    fmt=sym + "-",
                    color=col,
                    ms=2.85 if k == 0 else 2.6,
                    mfc="white" if k == 0 else col,
                    mew=0.64,
                    lw=0.85,
                    elinewidth=0.57,
                    capsize=1.13,
                    capthick=0.6,
                )
                expected = summaries.loc[
                    [(sp, mo, n) for n in pcs], ["Delta_PCC_vs_128_Mean", "Delta_PCC_vs_128_SD"]
                ]
                np.testing.assert_allclose(expected.values, np.c_[mn, sd], rtol=0, atol=1e-12)
            for u, _ in curves:
                assert np.all(np.diff(u) > 0)
            xs = np.sort(np.concatenate([u for u, _ in curves]))[1:-1]
            ax.fill_between(
                xs,
                *[np.interp(xs, u, v) for u, v in curves],
                fc="#38B39E",
                alpha=0.15,
                ec="none",
                zorder=0.2,
            )
    text(fig, 92, 123.0, "Number of principal components", 7.3)

    # d. Keep all centers at measured coordinates. An outer ring and an inner
    # square distinguish the two coupled models when scores nearly coincide.
    panel(fig, 1, 128.5, "d")
    m5 = [B, U, V, P, I]
    raw = tables[15].loc[(tables[15].CV == R) & tables[15].Model.isin(m5)]
    assert len(raw) == 550 and not raw.duplicated(["Species", "Trait", "Fold", "Model"]).any()
    fields = ["PICP90_pct", "Width90_Std", "CRPS_Std"]
    assert np.isfinite(raw[fields]).all().all()
    unit = raw.groupby(["Species", "Trait", "Model"])[fields].mean()
    assert unit.shape == (110, 3)
    mean = unit.groupby(["Species", "Model"]).mean()
    given = (
        tables[5]
        .loc[(tables[5].CV == R) & tables[5].Model.isin(m5)]
        .set_index(["Species", "Model"])
    )
    np.testing.assert_allclose(
        given.loc[mean.index, [c + "_Mean" for c in fields]].values, mean.values, rtol=0, atol=1e-12
    )
    symbols = {
        B: ("+", ink, "none", 5.1),
        U: ("^", purple, purple, 3.65),
        V: ("s", "#80529F", "none", 5.15),
        P: ("o", teal, "none", 6.0),
        I: ("s", navy, navy, 2.65),
    }

    def point(mo):
        m, ec, fc, ms = symbols[mo]
        return dict(marker=m, ms=ms, mec=ec, mew=1.01 if mo in [B, P] else 0.83, mfc=fc, ls="none")

    legend(128.5, [Line2D([], [], label=mo, **point(mo)) for mo in m5], 6.98, sep=1.8)
    for j, sp in enumerate(S):
        left = 14.2 + j * 34.55
        ax = axes(fig, left, 136.1, 25.2, 21.5)
        text(fig, left + 12.60, 133.3, S[j], 6.85, weight="bold")
        ax.set_xlim(86.5, 92.0)
        ax.set_xticks([87, 88, 89, 90, 91, 92])
        ax.tick_params(axis="both", labelsize=6.45, pad=1.9, length=1.8)
        lims = [(2.47, 2.80), (2.92, 3.06), (3.03, 3.12), (2.95, 3.30), (2.80, 3.22)]
        ax.set_ylim(*lims[j])
        ax.set_yticks(
            [
                [2.5, 2.6, 2.7, 2.8],
                [2.94, 2.98, 3.02, 3.06],
                [3.04, 3.08, 3.12],
                [3, 3.1, 3.2, 3.3],
                [2.8, 2.9, 3, 3.1, 3.2],
            ][j]
        )
        ax.axvspan(89, 91, fc="#E9EEF2", ec="none", zorder=0.1)
        ax.axvline(90, color="#4A6375", ls=(0, (3.2, 2.0)), lw=0.90, zorder=0.8)
        for mo in [P, V, U, B, I]:
            dat = mean.loc[(sp, mo)]
            ax.plot(dat.PICP90_pct, dat.Width90_Std, **point(mo))
        if j == 0:
            ax.set_ylabel("Normalized Width90 (SD)", fontsize=6.75, labelpad=2)
        if sp == S[-1]:
            for mo, off, ha in [(V, (4.1, 4.4), "left"), (I, (0, -12.25), "center")]:
                dat = mean.loc[(sp, mo)]
                note = ax.annotate(
                    f"{dat.PICP90_pct:.1f}%",
                    (dat.PICP90_pct, dat.Width90_Std),
                    xytext=off,
                    textcoords="offset points",
                    va="center",
                    ha=ha,
                    color=symbols[mo][1],
                    fontsize=6.5,
                )
            fig.canvas.draw()
            label_box = note.get_window_extent(fig.canvas.get_renderer())
            assert ax.transData.transform((90, 0))[0] < label_box.x0 < label_box.x1 < ax.bbox.x1
    text(fig, 92, 164.4, "PICP90 (%)", 7.15)
    # e. The unit of pairing is the same held-out fold of the same trait.
    compared = [U, V, P, I]
    wide = raw.pivot(index=["Species", "Trait", "Fold"], columns="Model", values="CRPS_Std")
    assert wide.shape == (110, 5) and wide.notna().all().all()
    delta = wide[compared].sub(wide[B], axis=0).groupby(level=[0, 1]).mean()
    by_sp = delta.groupby(level=0).mean().loc[S]
    spread = delta.groupby(level=0).std().loc[S]
    totals = tables[2].query("Weighting=='Dataset'").loc[lambda t: t.CV == R].set_index("Model")
    panel(fig, 1, 170.4, "e")
    yr = np.array([0, 1, 2, 3, 4, 5.32])

    for j, mo in enumerate(compared):
        x = 22.5 + 39.3 * j
        ax = axes(fig, x, 175.3, 25.45, 33.0)
        text(fig, x + 17.8, 170.4, mo, 7.15, weight="bold")
        ax.set_xlim(-0.045, 0.022)
        ax.set_ylim(5.95, -0.63)
        ax.set_yticks(yr)
        ax.set_yticklabels(S + ["Overall"] if j == 0 else [""] * 6, fontsize=6.91)
        if j == 0:
            ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.tick_params(axis="y", length=0, pad=3.2)
        ax.set_xticks([-0.04, -0.02, 0, 0.02])
        ax.tick_params(axis="x", labelsize=6.3, length=2, pad=2)
        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, pos: f"{v:.2f}".replace("-", "−") if abs(v) > 1e-8 else "0")
        )
        ax.spines.left.set_visible(False)
        for t in [-0.04, -0.02]:
            ax.axvline(t, c="#E2EBEF", lw=0.45, zorder=0)
        ax.axhspan(4.72, 5.94, fc="#EAF3F6", ec="none", zorder=0.25)
        ax.axvline(0, c="#506879", lw=0.75, ls=(0, (2.6, 2.1)))
        col = [purple, "#70478E", teal, navy][j]
        mu = np.r_[by_sp[mo], by_sp[mo].mean()]
        err = np.r_[spread[mo], by_sp[mo].std()]
        rows = given.loc[
            [(sp, mo) for sp in S], ["Delta_CRPS_Std_Mean", "Delta_CRPS_Std_SD"]
        ].values
        np.testing.assert_allclose(rows, np.c_[mu[:-1], err[:-1]], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            totals.loc[mo, ["Delta_CRPS_Std_Mean", "Delta_CRPS_Std_SD"]].to_numpy(dtype=float),
            [mu[-1], err[-1]],
            rtol=0,
            atol=1e-12,
        )
        ax.errorbar(
            mu,
            yr,
            xerr=err,
            fmt=["^", "s", "o", "s"][j],
            ls="none",
            color=col,
            mfc=col if j in (0, 3) else "white",
            mec=col,
            mew=0.82,
            ms=3.15 if j != 2 else 3.5,
            capsize=1.15,
            elinewidth=0.85,
            capthick=0.7,
        )
        for i, v in enumerate(mu):
            lab = f"{v:+.4f}".replace("-", "−")
            ax.annotate(
                lab,
                (1.055, yr[i]),
                xycoords=("axes fraction", "data"),
                fontsize=6.67,
                ha="left",
                va="center",
                fontweight="bold" if i == 5 else "normal",
                color=col,
                annotation_clip=False,
            )

    text(fig, 99.0, 215.8, "ΔCRPS (standardized) relative to GBLUP", 7.3)
    return save(fig, 4, path)
