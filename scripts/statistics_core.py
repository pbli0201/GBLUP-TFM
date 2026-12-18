"""Paired trait tests and conditional resampling of GRM clusters."""

from fractions import Fraction
from itertools import combinations

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import false_discovery_control, rankdata

SEED = 20261214
DRAWS = 2000
KEY = ["CV", "Species", "Trait", "Fold"]
METRICS = ["PCC", "nRMSE", "R2", "Top10", "Top20"]


def _test(differences):
    """Enumerate the two inclusive tails by counting sums of doubled midranks."""
    x = np.asarray([d for d in differences if d != 0])
    ranks = (2 * rankdata(abs(x), method="average")).astype(int)
    n = len(x)
    total = n * (n + 1)
    assert n <= 60 and ranks.sum() == total
    counts = np.zeros(total + 1, dtype=np.int64)
    counts[0] = 1
    for r in ranks:
        counts[r:] = counts[r:] + counts[:-r]
    assert counts.sum() == 2**n
    plus = ranks[x > 0].sum()
    both = abs(2 * np.arange(total + 1) - total) >= abs(2 * plus - total)
    return dict(
        Test_Pairs=n,
        Zero_Pairs=len(differences) - n,
        Positive_Rank_Sum=plus / 2,
        Negative_Rank_Sum=(total - plus) / 2,
        P_Value=counts[both].sum() / 2**n,
    )


@njit
def _hits(weights, group, truth_order, pred_order, sizes):
    """Rank resampled copies by value then ID and intersect multiplicities."""
    result = np.full((len(sizes), len(pred_order), 2), np.nan)
    for b, size in enumerate(sizes):
        if size == 0:
            continue
        limits = (int((size + 9) // 10), int((size + 4) // 5))
        selected = np.zeros((2, len(group)), np.int32)
        count = 0
        for i in truth_order:
            copies = weights[b, group[i]]
            for h in range(2):
                if count < limits[h]:
                    selected[h, i] = min(limits[h] - count, copies)
            count += copies
            if count >= limits[1]:
                break
        for j in range(len(pred_order)):
            count = hit10 = hit20 = 0
            for i in pred_order[j]:
                copies = weights[b, group[i]]
                if count < limits[0]:
                    hit10 += min(copies, selected[0, i], limits[0] - count)
                hit20 += min(copies, selected[1, i], limits[1] - count)
                count += copies
                if count >= limits[1]:
                    break
            result[b, j, 0] = hit10 / limits[0]
            result[b, j, 1] = hit20 / limits[1]
    return result


def _fold(frame, models, labels, counts):
    """Use centered cluster sums to compute fold scores at each resample."""
    clusters, group = np.unique(frame.Cluster.to_numpy(), return_inverse=True)
    weights = np.ascontiguousarray(counts[:, np.searchsorted(labels, clusters)])
    y = frame.Target.to_numpy()[:, None]
    p = frame[models].to_numpy()
    sd = frame.Train_SD.iloc[0]
    assert (frame.Train_SD == sd).all() and np.isfinite(sd) and sd > 0
    assert np.isfinite(y).all() and np.isfinite(p).all()
    yt, pt = y - y.mean(), p - p.mean(axis=0)
    parts = np.column_stack((np.ones_like(y), yt, yt**2, pt, pt**2, pt * yt, (p - y) ** 2))
    by_cluster = np.zeros((len(clusters), parts.shape[1]))
    np.add.at(by_cluster, group, parts)
    # Contract over a small number of clusters without a threaded BLAS pool.
    sums = np.einsum("bk,kj->bj", weights, by_cluster)
    n, sy, syy = sums[:, :1], sums[:, 1:2], sums[:, 2:3]
    sp, spp, syp, sse = np.split(sums[:, 3:], 4, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        vy, vp = syy - sy**2 / n, spp - sp**2 / n
        valid = (n > 1) & (vy > 1e-13 * syy)
        pcc = np.where(valid & (vp > 1e-13 * spp), (syp - sy * sp / n) / np.sqrt(vy * vp), np.nan)
        r2 = np.where(valid, 1 - sse / vy, np.nan)
        error = np.sqrt(sse / n) / sd
    ids = frame.Sample_ID.to_numpy(dtype=str)
    order = np.stack([np.lexsort((ids, -v)) for v in p.T])
    size = n[:, 0].astype(np.int64)
    hits = _hits(weights, group, np.lexsort((ids, -y[:, 0])), order, size)
    return np.concatenate((np.stack((pcc, error, r2), axis=2), hits), axis=2), size


def _interval(t, s):
    """A missing fold invalidates the entire draw for the given endpoint."""
    valid = np.isfinite(t)
    assert valid.any() and (valid == np.isfinite(s)).all()
    low, high = np.quantile(t[valid], [0.025, 0.975])
    slo, shi = np.quantile(s[valid], [0.025, 0.975])
    return dict(
        CI_Lower=low,
        CI_Upper=high,
        Species_CI_Lower=slo,
        Species_CI_Upper=shi,
        Attempted_Draws=DRAWS,
        Valid_Draws=valid.sum(),
        Invalid_Draws=(~valid).sum(),
    )


def compute(pred, scores, models):
    """Compare later models against earlier ones in the supplied model order."""
    assert __debug__ and len(set(models)) == len(models)
    assert not pred.duplicated(["CV", "Species", "Trait", "Sample_ID"]).any()
    assert not pred[KEY + ["Sample_ID", "Cluster"]].isna().any().any()
    mapping = pred[["Species", "Sample_ID", "Cluster"]].drop_duplicates()
    assert not mapping.duplicated(["Species", "Sample_ID"]).any()
    rng = np.random.default_rng(SEED)
    draws = {}
    for species, subset in mapping.groupby("Species", sort=True):
        labels = np.sort(subset.Cluster.unique())
        k = len(labels)
        counts = rng.multinomial(k, np.full(k, 1 / k), size=DRAWS)
        # One copy of every cluster in the first row checks the original data.
        draws[species] = labels, np.vstack((np.ones(k), counts)).astype(np.int32)

    original = scores.set_index(KEY + ["Model"], verify_integrity=True)[METRICS].sort_index()
    pairs, intervals, audit, trait_intervals = [], [], [], []
    for cv, block in pred.groupby("CV", sort=False):
        samples, observed, sizes, species, keys = [], [], [], [], []
        for (sp, tr), trait in block.groupby(["Species", "Trait"], sort=True):
            by_fold, values, limits = [], [], []
            for fold, frame in trait.groupby("Fold", sort=True):
                key = (cv, sp, tr, fold)
                result, size = _fold(frame, models, *draws[sp])
                ref = original.loc[key, :].loc[models].to_numpy()
                assert np.isfinite(ref).all() and abs(ref - result[0]).max() < 1e-11
                by_fold.append(result[1:])
                values.append(ref)
                limits.append([(len(frame) + d - 1) // d for d in (10, 5)])
                audit.append(
                    dict(
                        zip(KEY, key),
                        Seed=SEED,
                        Test_Size=len(frame),
                        Species_Clusters=len(draws[sp][0]),
                        Fold_Clusters=frame.Cluster.nunique(),
                        Attempted_Draws=DRAWS,
                        Empty_Draws=(size[1:] == 0).sum(),
                        Undefined_PCC_Draws=(~np.isfinite(result[1:, :, 0])).any(axis=1).sum(),
                        Min_Size=size[1:].min(),
                        Max_Size=size[1:].max(),
                    )
                )
            assert len(by_fold) == 5
            samples.append(np.mean(by_fold, axis=0))
            observed.append(values)
            sizes.append(limits)
            species.append(sp)
            keys.append((sp, tr))
        observed = np.asarray(observed)
        samples = np.asarray(samples)
        # A trait interval requires only this trait's five folds in a draw.
        for a, (sp, tr) in enumerate(keys):
            for j in range(1, len(models)):
                d = observed[a, :, j, 0] - observed[a, :, 0, 0]
                sim = samples[a, :, j, 0] - samples[a, :, 0, 0]
                ok = np.isfinite(sim)
                low, high = np.quantile(sim[ok], [0.025, 0.975])
                trait_intervals.append(
                    dict(
                        CV=cv,
                        Species=sp,
                        Trait=tr,
                        Model=models[j],
                        Reference=models[0],
                        Delta_PCC=d.mean(),
                        Fold_SD=d.std(ddof=1),
                        CI_Lower=low,
                        CI_Upper=high,
                        Attempted_Draws=DRAWS,
                        Valid_Draws=ok.sum(),
                        Invalid_Draws=(~ok).sum(),
                    )
                )
        avg = samples.mean(axis=0)
        indices = [np.where(np.asarray(species) == sp)[0] for sp in sorted(set(species))]
        across = np.mean([samples[idx].mean(axis=0) for idx in indices], axis=0)
        for k, name in enumerate(METRICS):
            means = observed[:, :, :, k].mean(axis=1)
            macro = np.mean([means[idx].mean(axis=0) for idx in indices], axis=0)
            for j, model in enumerate(models):
                intervals.append(
                    dict(
                        CV=cv,
                        Model=model,
                        Metric=name,
                        Mean=means[:, j].mean(),
                        Species_Mean=macro[j],
                        **_interval(avg[:, j, k], across[:, j, k]),
                    )
                )
            for i, j in combinations(range(len(models)), 2):
                delta = observed[:, :, j, k] - observed[:, :, i, k]
                d = delta.mean(axis=1)
                ranked = d
                if name in ("Top10", "Top20"):
                    # Recover exact integer hit differences before ranking tied proportions.
                    den = np.asarray(sizes)[:, :, k - 3]
                    num = np.rint(delta * den).astype(int)
                    assert abs(num / den - delta).max() < 1e-12
                    ranked = [
                        sum(Fraction(int(x), int(y)) for x, y in zip(a, b)) / 5
                        for a, b in zip(num, den)
                    ]
                pairs.append(
                    dict(
                        CV=cv,
                        Model=models[j],
                        Reference=models[i],
                        Metric=name,
                        Mean_Difference=d.mean(),
                        SD_Difference=d.std(ddof=1),
                        Median_Difference=np.median(d),
                        Species_Mean_Difference=macro[j] - macro[i],
                        **_test(ranked),
                        **_interval(avg[:, j, k] - avg[:, i, k], across[:, j, k] - across[:, i, k]),
                    )
                )
    assert len(audit) * len(models) == len(scores)
    tests = pd.DataFrame(pairs)
    family = tests.groupby("Metric")["P_Value"]
    tests["Family_Size"] = family.transform("size")
    assert tests["Family_Size"].eq(56).all()
    tests["Q_Value"] = family.transform(lambda p: false_discovery_control(p, method="bh"))
    return tests, pd.DataFrame(intervals), pd.DataFrame(audit), pd.DataFrame(trait_intervals)
