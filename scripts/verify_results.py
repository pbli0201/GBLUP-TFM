"""Audit the public supplementary CSVs without individual data or model weights."""

import argparse
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from contract import (
    BASE,
    CVS,
    DIRECT,
    COUPLED,
    DISTRIBUTIONS,
    FOLD,
    MODELS,
    PANEL,
    TABLES,
    TKEY,
    read_tables,
)
from score import summarize
from statistics_core import METRICS, _test
from summaries import match, sensitivities


def verify(tables):
    (
        datasets,
        overall,
        traits,
        performance,
        species,
        pairs,
        bands,
        folds,
        pcs,
        cost,
        runs,
        search,
        split,
        variants,
        archive,
    ) = (tables[i] for i in range(1, 16))
    assert set(archive.Model) == set(MODELS) and set(archive.CV) == set(CVS)
    assert set(zip(archive.Species, archive.Trait)) == set(PANEL) and set(archive.Fold) == set(
        range(5)
    )
    assert archive.groupby(TKEY).size().eq(5).all()
    assert archive.groupby(["CV", "Model"]).N_Test.sum().eq(48182).all()
    meta = datasets[datasets.Species != "Total"].copy()
    assert meta[["Traits", "Paired_Individuals", "Valid_Observations"]].sum().tolist() == [
        22,
        12880,
        48182,
    ]
    for cv in CVS:
        part = traits[traits.CV == cv]
        assert part.Valid_Observations.sum() == 48182
        assert set(zip(part.Species, part.Trait)) == set(PANEL)
        match(
            part.groupby("Species", as_index=False).Valid_Observations.sum(),
            meta,
            ["Species"],
            ["Valid_Observations"],
        )
    match(archive[archive.Model == BASE], folds, FOLD, ["N_Test", "N_Train", "Train_SD"])
    assert (archive.RMSE / archive.Train_SD - archive.nRMSE).abs().max() < 1e-12
    for k in [10, 20]:
        assert (archive[f"K{k}"] == np.ceil(archive.N_Test * k / 100)).all()
        assert (archive[f"Hits{k}"] / archive[f"K{k}"] - archive[f"Top{k}"]).abs().max() < 1e-12
    match(
        summarize(folds, ["CV", "Species", "Trait"], ["REML_h2"]),
        traits,
        ["CV", "Species", "Trait"],
        ["REML_h2_Mean", "REML_h2_SD"],
    )
    fields = METRICS + ["Delta_PCC", "Delta_nRMSE"]
    z = summarize(archive, TKEY, fields + ["RMSE"])
    match(z, performance, TKEY, list(z.columns[len(TKEY) :]))
    by = ["CV", "Species", "Model"]
    short = {k + "_Mean": k for k in fields}
    z = summarize(performance.rename(columns=short), by, fields)
    match(z, species, by, list(z.columns[len(by) :]))
    for unit, source in [("Dataset", species), ("Trait", performance)]:
        means = source.groupby(["CV", "Model"], as_index=False)[
            [k + "_Mean" for k in METRICS]
        ].mean()
        match(means, overall[overall.Weighting == unit], ["CV", "Model"], list(means.columns[2:]))
    parts = archive.merge(folds[FOLD + ["h2_Band"]], on=FOLD, validate="m:1")
    group = ["CV", "h2_Band", "Model"]
    z = summarize(parts, group, fields[:3] + fields[-2:])
    match(z, bands, group, list(z.columns[len(group) :]))
    primary = archive[(archive.CV == CVS[0]) & archive.Model.isin(DIRECT + COUPLED)].copy()
    primary["PCs"] = 128
    primary["Delta_PCC_vs_128"] = primary.PCC - primary.PCC
    full = pd.concat([variants, primary[variants.columns]], ignore_index=True)
    series, _ = sensitivities(full, archive, meta)
    match(series, pcs, TABLES[9][2], ["Reference_PCs", "N", *list(pcs.columns[8:])])
    ok = (archive.CV == CVS[0]) & archive.Model.isin(DISTRIBUTIONS)
    assert ok.sum() == 550 and (archive.Distribution.ne("—") == ok).all()
    prob = ["PICP90_pct", "Width90_Std", "CRPS_Std", "Delta_CRPS_Std"]
    stats = [k + "_" + end for k in prob for end in ("Mean", "SD")]
    z = summarize(archive[ok].astype({k: float for k in prob}), TKEY, prob)
    match(z, performance[performance.PICP90_pct_Mean.ne("—")], TKEY, stats)
    z = summarize(z.rename(columns={k + "_Mean": k for k in prob}), by, prob)
    match(z, species[species.PICP90_pct_Mean.ne("—")], by, stats)
    z = summarize(z.rename(columns={k + "_Mean": k for k in prob}), ["CV", "Model"], prob)
    match(z, overall[overall.PICP90_pct_SD.ne("—")], ["CV", "Model"], stats)
    # Recover the exact paired signed-rank tests from fold hits and fold scores.
    blocks = {
        (cv, m): g.sort_values(FOLD).reset_index(drop=True)
        for (cv, m), g in archive.groupby(["CV", "Model"])
    }
    assert set(pairs.Metric) == set(METRICS)
    expected = {(MODELS[j], MODELS[i]) for j in range(len(MODELS)) for i in range(j)}
    for (_, cv), frame in pairs.groupby(["Metric", "CV"]):
        assert set(zip(frame.Model, frame.Reference)) == expected
    for t in pairs.itertuples():
        x, y = blocks[t.CV, t.Model], blocks[t.CV, t.Reference]
        if t.Metric.startswith("Top"):
            q = t.Metric[3:]
            num = x["Hits" + q] - y["Hits" + q]
            den = x["K" + q]
            assert (den == y["K" + q]).all()
            diff = [Fraction(int(i), int(j)) for i, j in zip(num, den)]
            values = [sum(diff[i : i + 5]) / 5 for i in range(0, 110, 5)]
        else:
            values = (x[t.Metric] - y[t.Metric]).to_numpy().reshape(22, 5).mean(axis=1)
        assert abs(float(sum(values) / len(values)) - t.Mean_Difference) < 1e-12
        for field, v in _test(values).items():
            assert abs(v - getattr(t, field)) < 1e-12
    for _, frame in pairs.groupby("Metric"):
        assert len(frame) == 56 and frame.Family_Size.eq(56).all()
        assert abs(false_discovery_control(frame.P_Value) - frame.Q_Value).max() < 1e-12
    # The recorded jobs use different timing boundaries.
    first = runs[runs.Repetition == 1]
    group = ["CV", "Species", "Representative_Trait", "Model"]
    c = (
        first.groupby(group)
        .agg(
            Folds=("Fold", "size"),
            Mean_Rebuild_s=("Rebuild_s", "mean"),
            Mean_Cached_s=("Cached_s", "mean"),
        )
        .reset_index()
    )
    match(c, cost[cost.Folds.ne("—")], group, ["Folds", "Mean_Rebuild_s", "Mean_Cached_s"])
    assert search.Inner_Fits.eq(24).all()
    for m, d in search.groupby("Model"):
        fields = ["Inner_Fit_s", "Inner_Predict_s", "Outer_Refit_s", "Outer_Predict_s"]
        if m == "RBF-SVR":
            fields += ["Inner_Kernel_s", "Outer_Kernel_s"]
        assert (
            d[fields].astype(float).sum(axis=1) - d.Cached_Search_and_Refit_s
        ).abs().max() < 1e-12
    assert split.groupby(FOLD).size().eq(4).all() and set(split.Split) == {
        "outer",
        "i0",
        "i1",
        "i2",
    }
    match(
        split.query("Split=='outer'").rename(columns={"Train_N": "N_Train", "Query_N": "N_Test"}),
        folds,
        FOLD,
        ["N_Train", "N_Test"],
    )
    print(
        "Verified 15 CSV schemas, 1,760 outer evaluations, 280 paired tests, weighted means, PC series, calibration and timing summaries."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, required=True)
    verify(read_tables(parser.parse_args().tables))
