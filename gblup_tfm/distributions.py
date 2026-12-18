"""Predictive distributions on the same phenotype scale as the point predictions."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .splits import scale


LEVELS = np.arange(1, 1000, dtype=np.float64) / 1000


def gblup_sd(geometry, train, query, genetic_variance, residual_variance, batch=None):
    """Return query phenotype SDs, including uncertainty in the fixed effects.

    Supply the output of splits.products, two disjoint index vectors, and the
    REML variance components of this training split. Batch labels cover the
    whole cohort. An omitted batch vector gives an intercept-only design.
    """
    gram, total, hetero, _ = geometry
    t, q = np.asarray(train), np.asarray(query)
    for ids in (t, q):
        if (
            ids.ndim != 1
            or not ids.size
            or ids.dtype.kind not in "iu"
            or ids.min() < 0
            or ids.max() >= len(total)
            or len(np.unique(ids)) != len(ids)
        ):
            raise ValueError("Expected unique, in-range training and query indices")
    if np.intersect1d(t, q).size:
        raise ValueError("Training and query indices must be disjoint")
    va, ve = float(genetic_variance), float(residual_variance)
    if not np.isfinite([va, ve]).all() or va < 0 or ve <= 0:
        raise ValueError("Expected nonnegative genetic and positive residual variances")

    labels = np.zeros(len(total), dtype=int) if batch is None else np.asarray(batch)
    if labels.shape != (len(total),) or labels.dtype.kind not in "iuUS":
        raise ValueError("Expected a complete batch label vector")
    levels, codes = np.unique(labels[t], return_inverse=True)
    if not np.isin(labels[q], levels).all():
        raise ValueError("Every query batch needs training observations")
    design = np.eye(len(levels))
    x = design[codes]
    xq = design[np.searchsorted(levels, labels[q])]

    # Center all three blocks with the training marker means.
    v = np.asarray(gram[np.ix_(t, t)], dtype=np.float64)
    c = np.asarray(gram[np.ix_(q, t)], dtype=np.float64)
    denom = scale(v, total[t], hetero[t])
    mu, cq = v.mean(axis=0), c.mean(axis=1)
    common = mu.mean()
    diag = (gram[q, q] - 2 * cq + common) / denom
    for block, center in ((v, mu), (c, cq)):
        block -= mu
        block -= center[:, None]
        block += common
        block /= denom
        block *= va
    v.flat[:: len(t) + 1] += ve

    # V is the training phenotype covariance and C is its query cross-covariance.
    chol = cho_factor(v, lower=True, overwrite_a=True)
    vx = cho_solve(chol, x)
    info = cho_factor(x.T @ vx, lower=True)
    reduction = np.einsum("ij,ji->i", c, cho_solve(chol, c.T))
    adj = xq - c @ vx
    fixed = np.einsum("ij,ji->i", adj, cho_solve(info, adj.T))
    variance = va * diag + ve - reduction + fixed
    if not np.isfinite(variance).all() or np.any(variance <= 0):
        raise ValueError("Invalid phenotype prediction-error variance")
    return np.sqrt(variance)


def coupled_gaussian(
    y, baseline, direct, inner_fold, outer_baseline, outer_direct, *, weight=None, held_weights=None
):
    """Return the coupled query means and one cross-fitted SD per outer split.

    The first four vectors describe the inner holdouts in a common row order.
    The query means use the pooled weight. Each inner block contributes errors
    computed with a weight estimated from the other two blocks. Supplied
    weights allow replay of the same calculation from saved split statistics.
    """
    from .core import convex_weight

    y, g, t, gq, tq = (
        np.asarray(x, dtype=float) for x in (y, baseline, direct, outer_baseline, outer_direct)
    )
    ids = np.asarray(inner_fold)
    if (
        y.ndim != 1
        or y.shape != g.shape
        or y.shape != t.shape
        or ids.shape != y.shape
        or ids.dtype.kind not in "iu"
        or set(ids) != {0, 1, 2}
    ):
        raise ValueError("Expected aligned inner holdouts with fold IDs 0, 1 and 2")
    if gq.ndim != 1 or not gq.size or gq.shape != tq.shape:
        raise ValueError("Expected aligned outer predictions")
    if not np.isfinite([y, g, t]).all() or not np.isfinite([gq, tq]).all():
        raise ValueError("Outcomes and predictions must be finite")
    if weight is None:
        weight = convex_weight(y, g, t)
    if held_weights is None:
        held_weights = [convex_weight(y[ids != j], g[ids != j], t[ids != j]) for j in range(3)]
    w = np.asarray(held_weights, dtype=float)
    if w.shape != (3,) or not np.all((0 <= w) & (w <= 1)) or not 0 <= weight <= 1:
        raise ValueError("Expected one pooled and three held-block weights in [0, 1]")
    residuals = (1 - w[ids]) * (y - g) + w[ids] * (y - t)
    sd = float(residuals.std(ddof=1))
    if not (sd > 0 and np.isfinite(sd)):
        raise ValueError("Invalid cross-fitted residual SD")
    return gq + weight * (tq - gq), sd


def native_quantiles(model, regressor, query):
    """Get the point estimate and 999 native quantiles from a fitted estimator.

    Columns 49 and 949 (zero-based) give the central 90% prediction interval.
    """
    if model == "TabPFN-3.5":
        raw = regressor.predict(query, output_type="full", quantiles=LEVELS.tolist())
        quantiles = np.stack(raw["quantiles"], axis=1)
    elif model == "TabICLv2":
        raw = regressor.predict(
            query, output_type=["mean", "variance", "quantiles"], alphas=LEVELS.tolist()
        )
        quantiles = np.asarray(raw["quantiles"])
    else:
        raise ValueError("Expected TabPFN-3.5 or TabICLv2")
    mean = np.asarray(raw["mean"], dtype=np.float32)
    if mean.shape != (len(query),) or not np.isfinite(mean).all():
        raise ValueError("Invalid native mean")
    if quantiles.shape != (len(query), LEVELS.size) or not np.isfinite(quantiles).all():
        raise ValueError("Invalid native quantile matrix")
    if (np.diff(quantiles, axis=1) < 0).any() or (quantiles[:, 949] <= quantiles[:, 49]).any():
        raise ValueError("Crossing quantiles or degenerate central interval")
    return mean, quantiles
