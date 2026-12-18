"""Compute held-out metrics, distributions and dimensionality effects from frozen predictions."""

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import ndtr, ndtri

from contract import (
    BASE,
    COUPLED,
    CVS,
    DIRECT,
    FKEY,
    FOLD,
    ID,
    MODELS,
    PANEL,
    PC,
    TRAITS,
    UNIT,
    read_input,
    species_names,
)

MEASURES = ["PCC", "nRMSE", "R2", "Delta_PCC", "Delta_nRMSE"]
CAL = ["CRPS_Std", "PICP90", "Width90", "Width90_Std"]


def check_rows(df, key, count):
    assert len(df) == count and not df.duplicated(key).any(), key
    assert not df.isna().any().any()
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()


def metrics(y, p, scale):
    assert scale > 0 and np.std(y) > 0 and np.std(p) > 0
    diff = p - y
    rmse = np.sqrt(np.mean(diff**2))
    return dict(
        PCC=np.corrcoef(y, p)[0, 1],
        nRMSE=rmse / scale,
        RMSE=rmse,
        R2=1 - (diff @ diff) / np.sum((y - y.mean()) ** 2),
    )


def summarize(df, by, values):
    assert not df[values].isna().any().any()
    t = df.groupby(by, sort=False)[values].agg(["mean", "std"])
    t.columns = [f'{c}_{op.title() if op=="mean" else "SD"}' for c, op in t.columns]
    assert not t.isna().any().any()
    return t.reset_index()


def score(inputs):
    x = read_input(
        inputs,
        "predictions",
        columns=ID + ["Target_Scale", "Target", "Train_SD", *MODELS, "Cluster", "Top5"],
    )
    inner = read_input(inputs, "inner", columns=ID + ["Inner_Fold", "Target", BASE, *DIRECT])
    genetics = read_input(inputs, "genetics")
    check_rows(x, ["CV", *UNIT, "Sample_ID"], 2 * 48182)
    check_rows(inner, ID, 8 * 48182)
    check_rows(genetics, FOLD, 220)
    assert set(x.CV) == set(CVS) and set(x.Fold) == set(range(5))
    assert set(zip(x.Species, x.Trait)) == set(PANEL)
    assert (x.Target_Scale == np.where(x.Species == "Huaxi cattle", "y_adj", "observed")).all()
    assert x.groupby(UNIT + ["Sample_ID"]).CV.nunique().eq(2).all()
    assert x.groupby(["CV", "Species", "Sample_ID"]).Fold.nunique().eq(1).all()
    assert x[x.CV == CVS[1]].groupby(["Species", "Cluster"]).Fold.nunique().eq(1).all()
    clusters = x[["Species", "Sample_ID", "Cluster"]].drop_duplicates()
    check_rows(clusters, ["Species", "Sample_ID"], 12880)
    assert clusters.groupby("Species").Cluster.nunique().to_dict() == {
        s: 100 if s == "Huaxi cattle" else 25 for s in TRAITS
    }
    inner = inner.merge(clusters, on=["Species", "Sample_ID"], validate="many_to_one")
    assert set(inner.Inner_Fold) == {0, 1, 2}
    membership = x.set_index(["CV", *UNIT, "Sample_ID"]).Fold.rename("Test_Fold")
    matched = inner.join(membership, on=["CV", *UNIT, "Sample_ID"], validate="many_to_one")
    assert matched.Test_Fold.notna().all() and (matched.Test_Fold != matched.Fold).all()
    assert matched.groupby(["CV", *UNIT, "Sample_ID"]).Fold.nunique().eq(4).all()
    assert inner[inner.CV == CVS[1]].groupby(FOLD + ["Cluster"]).Inner_Fold.nunique().eq(1).all()
    fit = inner.groupby(FOLD, sort=False)
    assert fit.ngroups == 220
    pars = genetics.set_index(FOLD)
    rows, features = [], []
    for key, test in x.groupby(FOLD, sort=False):
        meta = dict(zip(FOLD, key))
        a = pars.loc[key]
        train = fit.get_group(key)
        assert (len(train), len(test)) == (a.N_Train, a.N_Test)
        assert train.Inner_Fold.nunique() == 3 and test.Train_SD.nunique() == 1
        assert not set(test.Sample_ID) & set(train.Sample_ID)
        if key[0] == CVS[1]:
            assert not set(test.Cluster) & set(train.Cluster)
        y = test.Target.to_numpy()
        scale = test.Train_SD.iloc[0]
        h = a.Genetic_Variance / (a.Genetic_Variance + a.Residual_Variance)
        assert 0 <= h <= 1 and abs(h - a.REML_h2) < 1e-10
        attr = dict(
            **meta,
            N_Train=len(train),
            N_Test=len(test),
            Train_SD=scale,
            REML_h2=h,
            Top5_Median=test.Top5.median(),
        )
        for col in [
            "Genetic_Variance",
            "Residual_Variance",
            "Fixed_Rank",
            "GRM_Offdiag_Mean",
            "GRM_Offdiag_SD",
        ]:
            attr[col] = a[col]
        for col, m in zip(DIRECT, COUPLED):
            d = (train[col] - train.GBLUP).to_numpy()
            r = (train.Target - train.GBLUP).to_numpy()
            assert d @ d > 0
            w = np.clip((d @ r) / (d @ d), 0, 1)
            check = test.GBLUP + w * (test[col] - test.GBLUP)
            assert abs(check - test[m]).max() < 1e-8, (key, m, abs(check - test[m]).max())
            attr["Weight_" + m] = w
        features.append(attr)
        ids = test.Sample_ID.to_numpy(dtype=str)
        truth = np.lexsort((ids, -y))
        for m in MODELS:
            p = test[m].to_numpy()
            row = dict(
                **meta,
                Model=m,
                N_Train=len(train),
                N_Test=len(test),
                Train_SD=scale,
                **metrics(y, p, scale),
            )
            order = np.lexsort((ids, -p))
            for pct in (10, 20):
                k = int(np.ceil(len(test) * pct / 100))
                hits = np.count_nonzero(np.isin(order[:k], truth[:k]))
                row.update({f"K{pct}": k, f"Hits{pct}": hits, f"Top{pct}": hits / k})
            rows.append(row)
    scores = pd.DataFrame(rows)
    ref = scores[scores.Model == BASE][FOLD + ["PCC", "nRMSE"]]
    scores = scores.merge(ref, on=FOLD, suffixes=("", "_GBLUP"), validate="many_to_one")
    for field in ("PCC", "nRMSE"):
        scores["Delta_" + field] = scores[field] - scores.pop(field + "_GBLUP")
    check_rows(scores, FKEY, 1760)
    signals = pd.DataFrame(features)
    check_rows(signals, FOLD, 220)
    return x, scores, signals


def calibration(inputs, x):
    """Score native quantiles and normal predictive distributions on their own scales."""
    ref = x[x.CV == CVS[0]].set_index(ID, verify_integrity=True)
    gaussian = read_input(inputs, "gaussian", models=[BASE, *COUPLED])
    check_rows(gaussian, ID + ["Model"], 48182 * 3)
    assert set(gaussian.Model) == {BASE, *COUPLED}
    blocks = []
    for m, df in gaussian.groupby("Model", sort=False):
        sample = ref.loc[pd.MultiIndex.from_frame(df[ID])]
        y = sample.Target.to_numpy()
        mu, sigma = df.Location.to_numpy(), df.Scale.to_numpy()
        assert abs(mu - sample[m].to_numpy()).max() < 1e-7 and (sigma > 0).all()
        z = (y - mu) / sigma
        crps = sigma * (
            z * (2 * ndtr(z) - 1) + np.sqrt(2 / np.pi) * np.exp(-z * z / 2) - 1 / np.sqrt(np.pi)
        )
        b = df[ID + ["Model"]].copy()
        b["CRPS"] = crps
        b["Lower"] = mu - ndtri(0.95) * sigma
        b["Upper"] = mu + ndtri(0.95) * sigma
        blocks.append(b)
    tau = np.arange(1, 1000) / 1000
    for batch in pq.ParquetFile(inputs / "quantiles.parquet").iter_batches(batch_size=1500):
        df = species_names(batch.to_pandas())
        assert set(df.Model) <= set(DIRECT)
        sample = ref.loc[pd.MultiIndex.from_frame(df[ID])]
        q = np.stack(df.pop("Quantiles"))
        assert q.shape == (len(df), 999) and np.isfinite(q).all()
        assert (np.diff(q, axis=1) >= -1e-7 * sample.Train_SD.to_numpy()[:, None]).all()
        e = sample.Target.to_numpy()[:, None] - q
        loss = np.maximum(tau * e, (tau - 1) * e)
        # Integrate twice the quantile loss with flat endpoint extrapolation.
        df["CRPS"] = (
            (loss[:, 1:] + loss[:, :-1]) @ np.diff(tau)
            + tau[0] * (loss[:, 0] + np.maximum(-e[:, 0], 0))
            + (1 - tau[-1]) * (loss[:, -1] + np.maximum(e[:, -1], 0))
        )
        df["Lower"] = q[:, 49]
        df["Upper"] = q[:, 949]
        blocks.append(df)
    prob = pd.concat(blocks, ignore_index=True)
    check_rows(prob, ID + ["Model"], 48182 * 5)
    assert (prob.Upper > prob.Lower).all() and (prob.CRPS >= 0).all()
    prob = prob.join(ref[["Target", "Train_SD"]], on=ID, validate="many_to_one")
    prob["CRPS_Std"] = prob.CRPS / prob.Train_SD
    prob["PICP90"] = prob.Target.between(prob.Lower, prob.Upper).astype(float)
    prob["Width90"] = prob.Upper - prob.Lower
    prob["Width90_Std"] = prob.Width90 / prob.Train_SD
    check_rows(prob, ID + ["Model"], 48182 * 5)
    assert prob.groupby(ID).size().eq(5).all()
    folds = prob.groupby(FKEY, sort=False)[CAL].mean().reset_index()
    folds["N_Test"] = prob.groupby(FKEY, sort=False).size().to_numpy()
    folds["Distribution"] = np.select(
        [folds.Model == BASE, folds.Model.isin(DIRECT)],
        ["Gaussian prediction error", "Native quantiles"],
        "Gaussian OOF calibration",
    )
    check_rows(folds, FKEY, 550)

    return folds


def sensitivity(inputs, x):
    a = read_input(inputs, "pc_predictions", models=DIRECT + COUPLED)
    check_rows(a, ID + ["Model", "PCs"], 48182 * 20)
    assert set(a.PCs) == set(PC) and set(a.Model) == set(MODELS[4:]) and set(a.CV) == {CVS[0]}
    ref = x[x.CV == CVS[0]].set_index(ID, verify_integrity=True)
    a = a.join(ref[["Target", "Train_SD", "GBLUP", *MODELS[4:]]], on=ID, validate="many_to_one")
    assert not a.isna().any().any() and a.groupby(ID).size().eq(20).all()
    items = []
    for key, d in a.groupby(FKEY + ["PCs"], sort=False):
        y = d.Target.to_numpy()
        s = d.Train_SD.iloc[0]
        val = metrics(y, d.Prediction.to_numpy(), s)
        if key[-1] == 128:
            assert abs(d.Prediction - d[key[-2]]).max() < 1e-8
        items.append(
            dict(
                zip(FKEY + ["PCs"], key),
                N_Test=len(d),
                **val,
                Delta_PCC=val["PCC"] - np.corrcoef(y, d.GBLUP)[0, 1],
            )
        )
    folds = pd.DataFrame(items)
    ref128 = folds[folds.PCs == 128][FKEY + ["PCC"]].rename(columns={"PCC": "PCC_128"})
    folds = folds.merge(ref128, on=FKEY, validate="many_to_one")
    folds["Delta_PCC_vs_128"] = folds.PCC - folds.pop("PCC_128")
    check_rows(folds, FKEY + ["PCs"], 2200)

    return folds


def describe_cohorts(inputs, x, signals):
    marks = read_input(inputs, "markers").set_index("Species", verify_integrity=True)
    counts, info = [], []
    for sp, ts in TRAITS.items():
        a = x[(x.Species == sp) & (x.CV == CVS[0])]
        counts.append(
            dict(
                Species=sp,
                Paired_Individuals=a.Sample_ID.nunique(),
                Markers=marks.loc[sp, "Markers"],
                Traits=len(ts),
                Trait_Names=", ".join(ts),
                Valid_Observations=len(a),
                GRM_Clusters=a.Cluster.nunique(),
                Outer_Folds_per_Trait=5,
            )
        )
        for tr in ts:
            b = a[a.Trait == tr]
            record = dict(
                Species=sp, Trait=tr, Valid_Observations=len(b), Target_Scale=b.Target_Scale.iloc[0]
            )
            for cv, prefix in zip(CVS, ["Random", "Grouped"]):
                c = signals[(signals.Species == sp) & (signals.Trait == tr) & (signals.CV == cv)]
                assert (
                    len(c) == 5
                    and c.N_Test.sum() == len(b)
                    and (c.N_Train + c.N_Test == len(b)).all()
                )
                record.update(
                    {
                        prefix + "_Min_Test": c.N_Test.min(),
                        prefix + "_Max_Test": c.N_Test.max(),
                        prefix + "_Min_Train": c.N_Train.min(),
                        prefix + "_Max_Train": c.N_Train.max(),
                    }
                )
            info.append(record)
    overview, inventory = pd.DataFrame(counts), pd.DataFrame(info)
    assert overview.Valid_Observations.sum() == 48182 and overview.Paired_Individuals.sum() == 12880
    assert overview.Traits.sum() == len(inventory) == 22

    return overview, inventory


def genetic_summary(x, signals, folds):
    weights = list(signals.filter(like="Weight_").columns)
    z = summarize(
        signals,
        ["CV", *UNIT],
        ["REML_h2", "Genetic_Variance", "Residual_Variance", "GRM_Offdiag_Mean", "GRM_Offdiag_SD"]
        + weights,
    )
    z = z.rename(
        columns={
            "GRM_Offdiag_Mean_Mean": "Mean_of_GRM_Offdiag_Means",
            "GRM_Offdiag_Mean_SD": "Across_Fold_SD_of_GRM_Offdiag_Means",
            "GRM_Offdiag_SD_Mean": "Mean_of_GRM_Offdiag_SDs",
            "GRM_Offdiag_SD_SD": "Across_Fold_SD_of_GRM_Offdiag_SDs",
        }
    )
    med = x.groupby(["CV", *UNIT]).Top5.median().rename("Top5_Median").reset_index()
    z = z.merge(med, on=["CV", *UNIT], validate="one_to_one")
    for w in weights:
        endpoints = signals.groupby(["CV", *UNIT])[w]
        for v in [0, 1]:
            z = z.merge(
                endpoints.apply(lambda a: (a == v).sum()).rename(w + "_At_" + str(v)).reset_index(),
                on=["CV", *UNIT],
                validate="one_to_one",
            )
    signals["h2_Band"] = np.select(
        [signals.REML_h2 < 0.2, signals.REML_h2 < 0.5], ["h2 < 0.2", "0.2 <= h2 < 0.5"], "h2 >= 0.5"
    )
    strata = folds.merge(
        signals[FOLD + ["h2_Band", "REML_h2", "Top5_Median"] + weights],
        on=FOLD,
        validate="many_to_one",
    )
    bands = []
    for (cv, band, m), d in strata.groupby(["CV", "h2_Band", "Model"], sort=False):
        row = dict(
            CV=cv,
            h2_Band=band,
            Model=m,
            Species_Count=d.Species.nunique(),
            Trait_Count=len(d[UNIT].drop_duplicates()),
            Outer_Folds=len(d),
            Mean_h2=d.REML_h2.mean(),
            Mean_Fold_Top5_Median=d.Top5_Median.mean(),
            Mean_Weight=d["Weight_" + m].mean() if "Weight_" + m in weights else "—",
        )
        for k in MEASURES:
            row[k + "_Mean"] = d[k].mean()
            row[k + "_SD"] = d[k].std(ddof=1)
        bands.append(row)
    bands = pd.DataFrame(bands)

    assert bands.groupby(["CV", "Model"]).Outer_Folds.sum().eq(110).all()
    return z, bands
