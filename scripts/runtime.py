"""Summarize deployment records, classical searches and per-split timings."""

from itertools import product
import pandas as pd
import numpy as np
from contract import (
    DIRECT,
    DISTRIBUTIONS as dist,
    BASE as B,
    COUPLED,
    CVS,
    FKEY as row,
    FOLD as fold,
    TRAITS,
    read_input,
)
from summaries import attach, match


def build(inputs, f):
    R = CVS[0]
    U, T = DIRECT
    P, I = COUPLED
    traits = {k: " ".join(v) for k, v in TRAITS.items()}
    models = [B, "RBF-SVR", "GBoost", "LightGBM", U, T, P, I]
    dash = "—"
    replay = read_input(inputs, "runtime_deployment", models=dist)
    grid = read_input(inputs, "runtime_grid", models=models[1:4])
    jobs = read_input(inputs, "runtime_jobs")
    grm = read_input(inputs, "runtime_grm")
    calls = read_input(
        inputs,
        "runtime_models",
        models=DIRECT,
        columns=[
            *fold,
            "Split",
            "Train_N",
            "Query_N",
            "Model",
            "Worker_Span_s",
            "Fit_s",
            "Predict_s",
            "Peak_GPU_Allocated_MiB",
            "Peak_GPU_Reserved_MiB",
        ],
    )
    density = read_input(inputs, "runtime_density", models=DIRECT)
    rep = ["CV", "Species", "Representative_Trait", "Model"]
    key = ["CV", "Species", "Trait", "Fold"]
    for data, columns, count in [
        (replay, rep + ["Fold", "Repetition"], 149),
        (grid, key + ["Model"], 660),
        (jobs, key + ["Split"], 880),
        (grm, key + ["Split"], 880),
        (calls, key + ["Split", "Model"], 1760),
        (density, key + ["Model"], 220),
    ]:
        assert len(data) == count and not data.duplicated(columns).any()
        assert not data.isna().any().any()
        vals = data.select_dtypes(include="number").to_numpy()
        assert np.isfinite(vals).all() and (vals >= 0).all()
    assert (replay.Rebuild_s >= replay.Cached_s).all()
    assert (replay.Peak_GPU_Reserved_MiB >= replay.Peak_GPU_Allocated_MiB).all()
    assert replay.Repetition.min() == 1 and replay.Replay_RMS_per_Training_SD.max() < 0.002
    first = replay[replay.Repetition == 1]
    assert len(first) == 103 and len(first[first.Species == "Chicken"]) == 3
    full = first[first.Species != "Chicken"]
    grouped = full.groupby(rep, sort=False)
    assert grouped.Fold.nunique().eq(5).all() and set(full.Fold) == set(range(5))
    assert grid.Inner_Fits.eq(24).all() and grid.groupby(key).size().eq(3).all()
    assert set(grid.Model) == {"LightGBM", "GBoost", "RBF-SVR"}
    svr = grid.Model == "RBF-SVR"
    kernels = ["Inner_Kernel_s", "Outer_Kernel_s"]
    assert grid.loc[~svr, kernels].eq("—").all().all()
    terms = grid.loc[svr, kernels].astype(float)
    assert np.isfinite(terms.to_numpy()).all() and (terms > 0).all().all()
    columns = ["Inner_Fit_s", "Inner_Predict_s", "Outer_Refit_s", "Outer_Predict_s"]
    grid["Cached_Search_and_Refit_s"] = grid[columns].sum(axis=1, skipna=False)
    grid.loc[svr, "Cached_Search_and_Refit_s"] += terms.sum(axis=1)

    assert jobs.Model_Fits.eq(np.where(jobs.Split == "outer", 3, 24)).all()
    reps, tune, learn = replay, grid, calls
    assert learn.Fit_s.eq(dash).sum() == 9
    assert (
        len(reps) == 149
        and set(reps.Model) == set(dist)
        and set(reps.CV) == {R}
        and not reps.duplicated(
            row[:2] + ["Representative_Trait", "Fold", "Model", "Repetition"]
        ).any()
    )
    rt = reps.rename(columns={"Representative_Trait": "Trait"}).merge(
        f[row + ["N_Test"]], on=row, validate="m:1"
    )
    assert len(rt) == 149 and (rt.Test_N == rt.N_Test).all()
    pk = [
        "Peak_Rebuild_RSS_MiB",
        "Peak_Cached_RSS_MiB",
        "Peak_GPU_Allocated_MiB",
        "Peak_GPU_Reserved_MiB",
    ]
    times = []
    for sp, m in product(traits, models):
        sub = reps[(reps.Species == sp) & (reps.Model == m) & (reps.Repetition == 1)]
        n = len(sub)
        assert n == (0 if m not in dist else (1 if m in [B, P, I] else 0) if sp == "Chicken" else 5)
        fields = [R, sp, traits[sp].split()[0], m]
        if n:
            assert set(sub.Representative_Trait) == {fields[2]}
            values = [
                n,
                sub.Rebuild_s.mean(),
                sub.Rebuild_s.std() if n > 1 else dash,
                sub.Cached_s.mean(),
                sub.Cached_s.std() if n > 1 else dash,
                *sub[pk].max(),
            ]
        else:
            values = [dash] * 9
        times.append(fields + values)
    runtime = pd.DataFrame(
        times,
        columns=[
            "CV",
            "Species",
            "Representative_Trait",
            "Model",
            "Folds",
            "Mean_Rebuild_s",
            "SD_Rebuild_s",
            "Mean_Cached_s",
            "SD_Cached_s",
            *[k.replace("Peak_", "Max_") for k in pk],
        ],
    )
    # Split-specific timings. Each model and each timed phase has its own columns.
    split = fold + ["Split"]
    shared = jobs.rename(
        columns={
            "Model_Fits": "Search_Model_Fits",
            "Peak_Working_Set_MiB": "Search_Peak_Working_Set_MiB",
            "Import_s": "Search_Import_s",
            "Load_and_Audit_s": "Search_Load_and_Audit_s",
            "Job_Span_s": "Search_Job_Span_s",
        }
    )
    timing = grm.rename(columns={"Process_Peak_RSS_MiB": "Genomic_Process_Peak_RSS_MiB"}).merge(
        shared, on=split, validate="1:1"
    )
    decode = density
    for model in (U, T):
        exe = learn[learn.Model == model]
        match(timing, exe, split, ["Train_N", "Query_N"])
        cols = [
            "Worker_Span_s",
            "Fit_s",
            "Predict_s",
            "Peak_GPU_Allocated_MiB",
            "Peak_GPU_Reserved_MiB",
        ]
        timing = timing.merge(
            exe[split + cols].rename(columns={k: model + "_" + k for k in cols}),
            on=split,
            validate="1:1",
        )
        dec = decode[decode.Model == model].drop(columns="Model").copy()
        dec["Split"] = "outer"
        dec = dec.rename(
            columns={
                k: model + "_Decode_" + ("Total_s" if k == "Fit_Predict_Decode_s" else k)
                for k in dec
                if k not in split
            }
        )
        timing = attach(timing, dec, split, (timing.CV == R) & (timing.Split == "outer"))

    return runtime, reps, tune, timing
