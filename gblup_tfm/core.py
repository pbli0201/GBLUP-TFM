"""REML, training-domain PC projection and validation with nested prediction."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar

from .splits import nested_folds, products, scale


def convex_weight(y, baseline, direct):
    """Minimize squared error on pooled inner holdouts, including the two endpoints."""
    y, g, t = (np.asarray(a, dtype=float) for a in (y, baseline, direct))
    if not (
        y.ndim == 1 and y.size and y.shape == g.shape == t.shape and np.isfinite([y, g, t]).all()
    ):
        raise ValueError("Need three complete, aligned prediction vectors")
    diff = t - g
    norm = diff @ diff
    return float(np.clip(diff @ (y - g) / norm, 0, 1)) if norm else 0.0


def _spectrum(geometry, train, query):
    gram, total, hetero, _ = geometry
    kernel = gram[np.ix_(train, train)]
    cross = gram[np.ix_(query, train)]
    den = scale(kernel, total[train], hetero[train])
    mu = kernel.mean(axis=0)
    kernel = (kernel - mu[:, None] - mu + mu.mean()) / den
    cross = (cross - cross.mean(axis=1, keepdims=True) - mu + mu.mean()) / den
    eig, vec = eigh(kernel, driver="evd", overwrite_a=True)
    tol = np.finfo(float).eps * len(train) * max(eig[-1], 1)
    if eig[0] < -10 * tol:
        raise ValueError("Indefinite training kernel")
    eig[eig < tol] = 0
    return eig, vec, cross


def _pc_extension(gram, train, query, x, z):
    """Extend the primary 128 PCs with training-derived axes 129 through 256."""
    from scipy.sparse.linalg import LinearOperator, eigsh

    n = len(train)
    if n <= 257:
        raise ValueError("The 256-PC extension requires more than 257 training rows")
    raw = gram[np.ix_(train, train)].astype(np.float64)
    cross = gram[np.ix_(query, train)].astype(np.float64)

    def product(v):
        y = raw @ (v - v.mean(axis=0))
        return y - y.mean(axis=0)

    # Training standardization cancels the positive scalar in the relationship matrix.
    op = LinearOperator(raw.shape, matvec=product, matmat=product, dtype=np.float64)
    start = np.random.default_rng(41008).standard_normal(n)
    eig, axes = eigsh(op, k=257, which="LA", v0=start, tol=2e-12)
    eig, axes = eig[::-1].copy(), axes[:, ::-1].copy()
    if eig[255] <= 100 * np.finfo(float).eps * n * eig[0]:
        raise ValueError("Insufficient rank for 256 PCs")
    residual = np.linalg.norm(product(axes) - axes * eig, axis=0) / eig
    if not np.isfinite(residual).all() or residual.max() > 1e-6:
        raise ValueError("PC eigensolver did not converge")
    if any(eig[j] - eig[j + 1] < 1e-11 * eig[0] for j in (127, 255)):
        raise ValueError("Unresolved boundary in the PC spectrum")
    axes = axes[:, :256]
    axes *= np.sign(axes[np.abs(axes).argmax(axis=0), np.arange(256)])
    xt = axes * np.sqrt(n)
    zt = ((cross @ axes) - (raw.mean(axis=0) @ axes)[None, :]) * np.sqrt(n) / eig[:256]

    # Train-only alignment checks the prefix even for repeated eigenvalues.
    signs = np.sign(np.einsum("ij,ij->j", xt[:, :128], x.astype(float)))
    aligned, projected = xt[:, :128] * signs, zt[:, :128] * signs
    if np.max(np.abs(aligned - x)) > 5e-5:
        left, _, right = np.linalg.svd(xt[:, :128].T @ x.astype(float), full_matrices=False)
        rotation = left @ right
        aligned, projected = xt[:, :128] @ rotation, zt[:, :128] @ rotation
    if max(np.max(np.abs(aligned - x)), np.max(np.abs(projected - z))) > 3e-4:
        raise ValueError("Disagreement between projected PC prefixes")
    xt, zt = xt[:, 128:].astype(np.float32), zt[:, 128:].astype(np.float32)
    if np.max(np.abs(x.astype(float).T @ xt / n)) > 2e-5 or not np.isfinite(zt).all():
        raise ValueError("Invalid extended PC scores")
    return np.column_stack((x, xt)), np.column_stack((z, zt))


def _pcs(eig, vec, cross, count=128):
    if count not in (16, 32, 64, 128) or np.count_nonzero(eig) < 128:
        raise ValueError("Unsupported PC count or insufficient training rank")
    roots = np.sqrt(eig[:-129:-1])
    axes = vec[:, :-129:-1]
    x = (axes * roots).astype(np.float32)
    z = ((cross @ axes) / roots).astype(np.float32)
    mu, sd = x.mean(axis=0), x.std(axis=0)
    # All configurations share the standardized 128-axis prefix.
    x, z = ((v - mu) / sd for v in (x, z))
    return [np.ascontiguousarray(v[:, :count]) for v in (x, z)]


def _reml(eig, vec, cross, target, train_batch, query_batch):
    levels, idx = np.unique(train_batch, return_inverse=True)
    if not np.isin(query_batch, levels).all():
        raise ValueError("A held-out batch is absent from the training domain")
    df = len(target) - len(levels)
    if df <= 0 or np.all(target == target[0]):
        raise ValueError("No residual degrees of freedom or variation")
    design = vec.T @ np.eye(len(levels))[idx]
    rotated = vec.T @ target

    def objective(h, predict=False):
        v = 1 - h + h * eig
        weighted = design.T / v
        info = weighted @ design
        beta = np.linalg.solve(info, weighted @ rotated)
        r = rotated - design @ beta
        alpha = r / v
        if predict:
            return (
                beta[idx],
                beta[np.searchsorted(levels, query_batch)],
                h * (cross @ (vec @ alpha)),
                (r @ alpha) / df,
            )
        sign, logdet = np.linalg.slogdet(info)
        variance = (r @ alpha) / df
        if sign <= 0 or not variance > 0:
            raise ValueError("REML variance is not estimable")
        return np.log(v).sum() + logdet + df * np.log(variance)

    cap = 1 - 1e-8
    opt = minimize_scalar(objective, bounds=(0, cap), method="bounded", options={"xatol": 1e-10})
    if not opt.success:
        raise RuntimeError(opt.message)
    h = min((0.0, opt.x, cap), key=objective)
    return h, *objective(h, predict=True)


def cross_validate(
    dosage,
    y,
    protocol,
    *,
    predictor=None,
    batch=None,
    seeds=None,
    seed=20261207,
    pcs=128,
    classical=False,
    screen_python=None,
    distributions=False,
    **split,
):
    """Yield one record of aligned arrays per outer fold.

    predictor(X_train, y_train, X_query, seed) must return one prediction per query.
    A supplied batch vector activates training-only fixed-effect adjustment.
    Setting classical=True performs all three nested classical searches.
    A distribution-enabled predictor also accepts return_quantiles=True and
    returns (point_estimates, quantiles) for the outer fold.
    """
    from .classical import choose, evaluate
    from .distributions import coupled_gaussian, gblup_sd

    if classical and (predictor is not None or distributions):
        raise ValueError("Choose either the classical grid or a predictive distribution")
    if pcs != 128 and (predictor is None or protocol != "random"):
        raise ValueError("The PC series is defined for foundation models under random CV")
    if distributions and (protocol != "random" or pcs != 128):
        raise ValueError("Distributions are defined for the primary random-CV configuration")
    dosage = np.asarray(dosage)
    y = np.asarray(y, dtype=float)
    n = len(dosage)
    if y.shape != (n,) or np.isinf(y).any() or not np.isfinite(y).any():
        raise ValueError("Expected a trait vector with finite observations")
    labels = np.zeros(n, dtype=int) if batch is None else np.asarray(batch)
    if labels.shape != (n,) or labels.dtype.kind not in "iuUS":
        raise ValueError("Expected a complete categorical batch vector")
    if seeds is None:
        seeds = np.random.default_rng(seed).integers(0, 2**31 - 1, size=(5, 4))
    seeds = np.asarray(seeds)
    if (
        seeds.shape != (5, 4)
        or seeds.dtype.kind not in "iu"
        or np.any((seeds < 0) | (seeds >= 2**32))
    ):
        raise ValueError("Expected a 5 by 4 matrix of unsigned 32-bit seed values")
    geometry = products(dosage)
    outer, inner = nested_folds(geometry, protocol, seed=seed, **split)
    observed = np.isfinite(y)
    if set(outer[observed]) != set(range(5)):
        raise ValueError("An outer fold has no observations")

    def fit(train, query, state, *, final=False, winners=None):
        eig, vec, cross = _spectrum(geometry, train, query)
        h, fixed, offset, g, variance = _reml(
            eig, vec, cross, y[train], labels[train], labels[query]
        )
        target = y[train] if batch is None else y[train] - fixed
        if batch is None:
            g += offset
        result = dict(Row=query, GBLUP=g, h2=h)
        if final and distributions:
            result["GBLUP_SD"] = gblup_sd(
                geometry, train, query, variance * h, variance * (1 - h), batch
            )
        if classical:
            x, z = _pcs(eig, vec, cross)
            result["ML"] = evaluate(
                dosage, train, query, target, x, z, int(state), winners, screen_python
            )
        elif predictor is not None:
            if pcs == 256:
                x, z = _pc_extension(geometry[0], train, query, *_pcs(eig, vec, cross))
            else:
                x, z = _pcs(eig, vec, cross, pcs)
            args = x, target.astype(np.float32), z, int(state)
            if final and distributions:
                pred, result["Quantiles"] = predictor(*args, return_quantiles=True)
            else:
                pred = predictor(*args)
            pred = np.asarray(pred, dtype=float)
            if pred.shape != query.shape or not np.isfinite(pred).all():
                raise ValueError("Invalid direct predictions")
            result["direct"] = pred
        result["y_adj"] = y[query] if batch is None else y[query] - offset
        return result

    for k in range(5):
        train = np.flatnonzero(observed & (outer != k))
        query = np.flatnonzero(observed & (outer == k))
        winners = None
        if predictor is not None or classical:
            ids = inner[train, k]
            if set(ids) != {0, 1, 2}:
                raise ValueError("An inner fold has no observations")
            oof = np.full((3, len(train)), np.nan)
            candidates = []
            for j in range(3):
                held = ids == j
                valid = fit(train[~held], train[held], seeds[k, j])
                if classical:
                    candidates.append((valid["y_adj"], valid["ML"]))
                else:
                    oof[:, held] = [valid["y_adj"], valid["GBLUP"], valid["direct"]]
            if classical:
                winners = choose(candidates)
            else:
                w = convex_weight(*oof)
        result = fit(train, query, seeds[k, 3], final=True, winners=winners)
        result["OuterFold"] = k
        if classical:
            result.update(result.pop("ML"))
            result["Selections"] = winners
        elif predictor is not None:
            result["Weight"] = w
            g, t = result["GBLUP"], result["direct"]
            if distributions:
                result["combined"], result["Coupled_SD"] = coupled_gaussian(
                    *oof, ids, g, t, weight=w
                )
            else:
                result["combined"] = g + w * (t - g)
        yield result
