"""Construct the published tables from paired measurements."""

import numpy as np
import pandas as pd
from contract import (
    BASE as B,
    DIRECT,
    COUPLED,
    CVS,
    DISTRIBUTIONS as dist,
    FKEY as row,
    FOLD as fold,
    PANEL,
    TKEY as tm,
    TRAITS,
    UNIT as st,
)
from score import summarize as summary

R, G = CVS
U, T = DIRECT
P, I = COUPLED
traits = {k: " ".join(v) for k, v in TRAITS.items()}
ct = ["CV", *st]
dm = ["CV", "Species", "Model"]
cm = ["CV", "Model"]
dash = "—"
metrics = ["PCC", "nRMSE", "R2", "Top10", "Top20"]


def match(x, y, by, fields):
    left, right = [d.set_index(by, verify_integrity=True).sort_index() for d in (x, y)]
    assert len(left) == len(right) and (left.index == right.index).all(), (
        by,
        left.index.symmetric_difference(right.index)[:3],
    )
    err = np.abs(left[fields].to_numpy(float) - right[fields].to_numpy(float)).max()
    assert err < 1e-12, (by, fields, err)
    return float(err)


# Attach columns only on the prespecified set of eligible keys.
def attach(frame, data, by, eligible):
    dest = frame.set_index(by, verify_integrity=True)
    add = data.set_index(by, verify_integrity=True)
    target = dest.index[np.asarray(eligible)]
    assert not set(add.columns) & set(dest.columns)
    assert len(target) == len(add) and target.isin(add.index).all() and not add.isna().any().any()
    return dest.join(
        add.reindex(dest.index, fill_value=dash), how="left", validate="1:1"
    ).reset_index()


def study_population(co, inv, gf, sig):
    assert co[["Paired_Individuals", "Traits", "Valid_Observations"]].sum().tolist() == [
        12880,
        22,
        48182,
    ]
    assert dict(zip(co.Species, co.Trait_Names.str.replace(",", ""))) == traits
    effects = {
        s: ("Training-fold batch adjustment" if s == "Huaxi cattle" else "Observed phenotype")
        for s in traits
    }
    co["Phenotype"] = co.Species.map(effects)
    co.loc[5] = [
        "Total",
        co.Paired_Individuals.sum(),
        dash,
        co.Traits.sum(),
        dash,
        co.Valid_Observations.sum(),
        co.GRM_Clusters.sum(),
        5,
        "Batch adjustment in Huaxi cattle only",
    ]
    assert len(gf) == 220 and not gf.duplicated(fold).any()
    assert (
        gf.REML_h2 - gf.Genetic_Variance / (gf.Genetic_Variance + gf.Residual_Variance)
    ).abs().max() < 1e-12
    inv = inv.merge(
        co.iloc[:5][["Species", "Paired_Individuals", "Markers"]], on="Species", validate="m:1"
    )
    inv["Missing_Observations"] = inv.Paired_Individuals - inv.Valid_Observations
    inv["Missing_Percent"] = 100 * inv.Missing_Observations / inv.Paired_Individuals
    inv["Fixed_Effects"] = np.where(
        inv.Species == "Huaxi cattle", "Intercept and batch", "Intercept"
    )
    assert inv.Missing_Observations.sum() == 3251
    for cv, prefix in [(R, "Random"), (G, "Grouped")]:
        h = sig.loc[sig.CV == cv, st + ["REML_h2_Mean", "REML_h2_SD"]]
        inv = inv.merge(
            h.rename(columns={k: prefix + "_" + k for k in h.columns[2:]}), on=st, validate="1:1"
        )
        for size in ("Train", "Test"):
            z = gf[gf.CV == cv].groupby(st)["N_" + size].agg(["min", "max"])
            for stat in ("min", "max"):
                assert (
                    inv.set_index(st)[prefix + "_" + stat.title() + "_" + size].sort_index()
                    == z[stat]
                ).all()
    assert len(inv) == 22
    weights = ["Weight_" + m + "_Mean" for m in (P, I)]
    context = (
        sig.groupby(["Species", "CV"], sort=False)[weights + ["Top5_Median", "REML_h2_Mean"]]
        .mean()
        .reset_index()
    )
    context["Traits"] = context.Species.map(co.set_index("Species").Traits)
    for k in ("REML_h2", "Weight_" + P, "Weight_" + I):
        match(summary(gf, ct, [k]), sig, ct, [k + "_Mean", k + "_SD"])
    # One row per dataset, retaining both protocol endpoints and the cohort total.
    cohort = co.copy()
    for cv, prefix in [(R, "Random_"), (G, "Grouped_")]:
        c = context[context.CV == cv]
        match(c, co.iloc[:5], ["Species"], ["Traits"])
        cols = weights + ["Top5_Median", "REML_h2_Mean"]
        cohort = attach(
            cohort,
            c[["Species", *cols]].rename(columns={k: prefix + k for k in cols}),
            ["Species"],
            cohort.Species != "Total",
        )

    # Trait inventory and genetic estimates. Keep one copy of REML heritability.
    trait_info = []
    for cv, prefix in [(R, "Random_"), (G, "Grouped_")]:
        cols = [k for k in inv if k.startswith(prefix)]
        view = inv[
            st
            + [
                "Valid_Observations",
                "Missing_Observations",
                "Missing_Percent",
                "Target_Scale",
                "Fixed_Effects",
                *cols,
            ]
        ]
        view = view.rename(columns={k: k[len(prefix) :] for k in cols})
        genetic = sig[sig.CV == cv]
        match(view, genetic, st, ["REML_h2_Mean", "REML_h2_SD"])
        view.insert(0, "CV", cv)
        trait_info.append(
            view.drop(columns=["REML_h2_Mean", "REML_h2_SD"]).merge(genetic, on=ct, validate="1:1")
        )
    inventory = pd.concat(trait_info, ignore_index=True)

    return cohort, inventory


def performance(f, ti, cal, overall, band, gf, co):
    keys = PANEL
    perf = summary(
        f, tm, ["PCC", "nRMSE", "R2", "RMSE", "Delta_PCC", "Delta_nRMSE", "Top10", "Top20"]
    )
    ds = summary(
        perf.rename(columns={k + "_Mean": k for k in metrics + ["Delta_PCC", "Delta_nRMSE"]}),
        dm,
        metrics + ["Delta_PCC", "Delta_nRMSE"],
    )
    ds["Traits"] = ds.Species.map({s: len(x.split()) for s, x in traits.items()})
    col = ds.groupby(["Species", "CV"]).PCC_Mean
    ds["Column_Rank"] = col.rank(ascending=False, method="min").astype(int)
    ds["Column_best"] = ds.Column_Rank == 1
    ds["Within_column_relative_PCC"] = (ds.PCC_Mean - col.transform("min")) / (
        col.transform("max") - col.transform("min")
    )
    wide = ds.pivot(index=["Species", "Model", "Traits"], columns="CV")
    wide.columns = [("Random_" if cv == R else "Grouped_") + k for k, cv in wide.columns]
    wide = wide.reset_index()
    plot_order = ds[ds.CV == R].groupby("Model").PCC_Mean.mean().rank(ascending=False).astype(int)
    for k in metrics:
        wide["Shift_" + k] = wide["Grouped_" + k + "_Mean"] - wide["Random_" + k + "_Mean"]
    for k in metrics:
        means = (
            perf.groupby(cm)[k + "_Mean"]
            .mean()
            .rename("Mean")
            .to_frame()
            .join(ds.groupby(cm)[k + "_Mean"].mean().rename("Species_Mean"))
            .reset_index()
        )
        match(means, overall[overall.Metric == k], cm, ["Mean", "Species_Mean"])
    margin = 0.002
    ti["Margin"] = margin
    ti["Outcome"] = np.select(
        [ti.Delta_PCC > margin, ti.Delta_PCC < -margin], ["Win", "Loss"], "Tie"
    )
    assert len(ti) == 308 and set(ti.Reference) == {B}
    match(
        ti,
        perf[perf.Model != B].rename(
            columns={"Delta_PCC_Mean": "Delta_PCC", "Delta_PCC_SD": "Fold_SD"}
        ),
        tm,
        ["Delta_PCC", "Fold_SD"],
    )
    strat = f.merge(gf[fold + ["h2_Band", "REML_h2", "Top5_Median"]], on=fold, validate="m:1")
    bandkeys = ["CV", "h2_Band", "Model"]
    match(
        summary(strat, bandkeys, metrics[:3] + ["Delta_PCC", "Delta_nRMSE"]),
        band,
        bandkeys,
        [k + "_" + s for k in metrics[:3] + ["Delta_PCC", "Delta_nRMSE"] for s in ("Mean", "SD")],
    )
    assert (band.Mean_Weight.eq(dash) == ~band.Model.isin([P, I])).all()
    assert (
        set(cal.CV) == {R}
        and set(cal.Model) == set(dist)
        and len(cal) == 550
        and not cal.duplicated(row).any()
    )
    zz = cal.merge(f[row + ["N_Test", "Train_SD"]], on=row, validate="1:1")
    assert len(zz) == 550 and (zz.N_Test_x == zz.N_Test_y).all()
    assert (zz.Width90_Std - zz.Width90 / zz.Train_SD).abs().max() < 1e-12
    cal["PICP90_pct"] = 100 * cal.PICP90
    cal = cal.merge(
        cal.loc[cal.Model == B, fold + ["CRPS_Std"]].rename(columns={"CRPS_Std": "Base"}),
        on=fold,
        validate="m:1",
    )
    cal["Delta_CRPS_Std"] = cal.CRPS_Std - cal.pop("Base")
    probs = ["PICP90_pct", "Width90_Std", "CRPS_Std", "Delta_CRPS_Std"]
    calt = summary(cal, tm, probs)
    short = {k + "_Mean": k for k in probs}
    cald = summary(calt.rename(columns=short), dm, probs)
    calo = summary(cald.rename(columns=short), cm, probs)
    cald["Unit"] = "traits"
    cald["N"] = cald.Species.map(co.set_index("Species").Traits)
    calo["Unit"] = "datasets"
    calo["N"] = len(traits)
    calo["Species"] = "Overall"
    sels = []
    for k in (10, 20):
        t = f[row + ["Top" + str(k)]].rename(columns={"Top" + str(k): "Overlap"})
        t = t.merge(
            t.loc[t.Model == B, fold + ["Overlap"]].rename(columns={"Overlap": "Base"}),
            on=fold,
            validate="m:1",
        )
        t["Delta_pp"] = 100 * (t.Overlap - t.Base)
        t["Overlap_pct"] = 100 * t.Overlap
        s = summary(t, tm, ["Overlap_pct", "Delta_pp"])
        s["Top_percent"] = k
        s["Reference"] = B
        sels.append(s)
    selt = pd.concat(sels, ignore_index=True)
    seld = (
        selt.groupby(dm + ["Reference", "Top_percent"], sort=False)
        .agg(
            Overlap_pct_Mean=("Overlap_pct_Mean", "mean"),
            Overlap_pct_SD=("Overlap_pct_Mean", "std"),
            Mean_pp=("Delta_pp_Mean", "mean"),
            SD_pp=("Delta_pp_Mean", "std"),
            Traits=("Trait", "size"),
        )
        .reset_index()
    )
    # The weighting unit is a row key. Absolute intervals and paired intervals have distinct estimands.
    draws = ["Attempted_Draws", "Valid_Draws", "Invalid_Draws"]
    assert not overall[cm + draws].drop_duplicates().duplicated(cm).any()
    agg = []
    for unit, prefix, value, n in [
        ("Dataset", "Species_", "Species_Mean", len(traits)),
        ("Trait", "", "Mean", len(keys)),
    ]:
        z = overall[cm + draws].drop_duplicates().copy()
        z.insert(2, "Weighting", unit)
        z.insert(3, "N", n)
        for k in metrics:
            x = overall.loc[
                overall.Metric == k, cm + [value, prefix + "CI_Lower", prefix + "CI_Upper"]
            ].copy()
            x.columns = cm + [k + suffix for suffix in ("_Mean", "_CI_Lower", "_CI_Upper")]
            z = z.merge(x, on=cm, validate="1:1")

        values = cald if unit == "Dataset" else calt
        vals = values.groupby(cm, sort=False)[[k + "_Mean" for k in probs]].mean().reset_index()
        z = attach(z, vals, cm, (z.CV == R) & z.Model.isin(dist))
        z["Runtime_Table"] = np.where(
            z.Model.isin(["RBF-SVR", "GBoost", "LightGBM"]),
            "Table S12",
            np.where(z.CV == R, "Table S10", dash),
        )
        agg.append(z)
    global_scores = pd.concat(agg, ignore_index=True)
    global_scores = attach(
        global_scores,
        calo[cm + [k + "_SD" for k in probs]].assign(Weighting="Dataset"),
        cm + ["Weighting"],
        (global_scores.CV == R)
        & global_scores.Model.isin(dist)
        & (global_scores.Weighting == "Dataset"),
    )
    # Absolute overlaps are fractions. Changes from GBLUP are percentage points.
    for level, sel, by in [(perf, selt, tm), (ds, seld, dm)]:
        for k in (10, 20):
            z = sel[sel.Top_percent == k]
            assert set(z.Reference) == {B}
            for stat in ("Mean", "SD"):
                source = "Top" + str(k) + "_" + stat
                dest = "Overlap_pct_" + stat
                match(level.assign(**{dest: 100 * level[source]}), z, by, [dest])
            if by == dm:
                match(level, z, by, ["Traits"])
            delta = ["Delta_pp_Mean", "Delta_pp_SD"] if by == tm else ["Mean_pp", "SD_pp"]
            keyed = z.set_index(by, verify_integrity=True).loc[level.set_index(by).index]
            for name, stat in zip(delta, ["Mean", "SD"]):
                level[f"Delta_Top{k}_pp_{stat}"] = keyed[name].to_numpy()

    interval = ti[tm + ["CI_Lower", "CI_Upper", *draws, "Margin", "Outcome"]].rename(
        columns={"CI_Lower": "Delta_PCC_CI_Lower", "CI_Upper": "Delta_PCC_CI_Upper"}
    )
    trait_scores = attach(perf, interval, tm, perf.Model != B)
    trait_scores = attach(
        trait_scores, calt, tm, (trait_scores.CV == R) & trait_scores.Model.isin(dist)
    )
    ds["Figure_Row"] = ds.Model.map(plot_order)
    ds = ds.sort_values(
        ["Figure_Row", "Species", "CV"],
        key=lambda x: (
            x.map({s: i for i, s in enumerate(traits)})
            if x.name == "Species"
            else x.map({R: 0, G: 1}) if x.name == "CV" else x
        ),
    ).reset_index(drop=True)
    shift = wide[["Species", "Model", *["Shift_" + k for k in metrics]]].copy()
    shift["CV"] = G
    dataset_scores = attach(ds, shift, dm, ds.CV == G)
    match(
        ds[(ds.CV == R) & ds.Model.isin(dist)], cald.rename(columns={"N": "Traits"}), dm, ["Traits"]
    )
    dataset_scores = attach(
        dataset_scores, cald.drop(columns=["Unit", "N"]), dm, (ds.CV == R) & ds.Model.isin(dist)
    )

    # Test size is present once. A single percentage field represents interval coverage.
    assert (cal.PICP90_pct == 100 * cal.PICP90).all()
    archive_full = attach(
        f,
        cal[
            row
            + ["Distribution", "PICP90_pct", "Width90", "Width90_Std", "CRPS_Std", "Delta_CRPS_Std"]
        ],
        row,
        (f.CV == R) & f.Model.isin(dist),
    )

    return global_scores, trait_scores, dataset_scores, archive_full


def sensitivities(pcf, f, co):
    assert len(pcf) == 2200 and set(pcf.PCs) == {16, 32, 64, 128, 256} and set(pcf.CV) == {R}
    assert set(pcf.Model) == {U, T, P, I} and not pcf.duplicated(row + ["PCs"]).any()
    match(pcf[pcf.PCs == 128], f[(f.CV == R) & f.Model.isin([U, T, P, I])], row, ["PCC", "N_Test"])
    test128 = pcf.merge(pcf.loc[pcf.PCs == 128, row + ["PCC"]], on=row, validate="m:1")
    assert (test128.PCC_x - test128.PCC_y - test128.Delta_PCC_vs_128).abs().max() < 1e-12
    pct = summary(pcf, tm + ["PCs"], ["PCC", "nRMSE", "R2", "Delta_PCC_vs_128"])
    cols_pcs = ["PCC", "nRMSE", "R2", "Delta_PCC_vs_128"]
    pc_summary = pct.copy()
    pc_summary["Unit"] = "folds"
    pc_summary["N"] = (
        pcf.groupby(tm + ["PCs"]).size().loc[pct.set_index(tm + ["PCs"]).index].to_numpy()
    )
    pc_summary["Reference_PCs"] = 128
    pc_ds = summary(pct.rename(columns={k + "_Mean": k for k in cols_pcs}), dm + ["PCs"], cols_pcs)
    pc_ds["Trait"] = dash
    pc_ds["Unit"] = "traits"
    pc_ds["N"] = pc_ds.Species.map(co.set_index("Species").Traits)
    pc_ds["Reference_PCs"] = 128
    pc_table = pd.concat([pc_ds, pc_summary], ignore_index=True)[
        tm
        + ["PCs", "Reference_PCs", "Unit", "N"]
        + [k + "_" + s for k in cols_pcs for s in ("Mean", "SD")]
    ]
    base_pc = f[(f.CV == R) & f.Model.isin([U, T, P, I])]
    match(pcf[pcf.PCs == 128], base_pc, row, ["N_Test", "PCC", "nRMSE", "RMSE", "R2", "Delta_PCC"])
    other_pc = pcf[pcf.PCs != 128].copy()

    return pc_table, other_pc
