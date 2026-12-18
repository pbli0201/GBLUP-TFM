"""Inner validation and outer prediction for three conventional ML baselines."""

from pathlib import Path
import subprocess
import tempfile
import warnings

import numpy as np

MODELS = ("GBoost", "LightGBM", "RBF-SVR")


def candidate_grid(model):
    """Yield keys in tie-breaking order: PC128, smaller complexity, smaller budget."""
    if model == "RBF-SVR":
        for rep in ("PC128", "FullSNP"):
            for c in (1.0, 10.0):
                for scale in (0.25, 1.0):
                    yield (model, rep, c, scale)
    elif model in MODELS:
        for rep in ("PC128", "PC128_Lasso"):
            for size in (2, 3) if model == "GBoost" else (7, 31):
                for count in (150, 400):
                    yield (model, rep, size, count)
    else:
        raise ValueError(model)


def choose(inner):
    """Pool squared losses across individuals, giving larger folds more weight."""
    if len(inner) != 3:
        raise ValueError("Expected three inner validation splits")
    result = {}
    for model in MODELS:
        candidates = list(candidate_grid(model))
        losses = []
        for key in candidates:
            weighted = []
            for y, pred in inner:
                if y.ndim != 1 or not len(y) or pred[key].shape != y.shape:
                    raise ValueError("Misaligned inner predictions")
                weighted.append(len(y) * np.mean((y - pred[key]) ** 2))
            losses.append(sum(weighted) / sum(len(y) for y, _ in inner))
        if not np.isfinite(losses).all():
            raise ValueError("Nonfinite candidate loss")
        result[model] = candidates[int(np.argmin(losses))]
    return result


def _markers(dosage, train, query, target, screen_python):
    p = dosage.shape[1]
    x = np.empty((len(train), p), dtype=np.float32, order="F")
    mu = np.empty(p, dtype=np.float32)
    sd = np.empty_like(mu)
    for j in range(0, p, 4096):
        s = slice(j, j + 4096)
        a = x[:, s]
        a[:] = dosage[:, s][train]
        mu[s], sd[s] = a.mean(axis=0), a.std(axis=0)
        a -= mu[s]
        a /= np.where(sd[s] > 0, sd[s], 1.0)
    keep = np.flatnonzero(sd)
    if not len(keep):
        raise ValueError("No polymorphic training markers")
    if len(keep) < p:
        x = np.asfortranarray(x[:, keep])
    if screen_python is None:
        from .screen import select_markers

        selected = select_markers(x, target)
    else:
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            np.save(work / "x.npy", x, allow_pickle=False)
            np.save(work / "target.npy", target, allow_pickle=False)
            subprocess.run(
                [str(screen_python), "-B", str(Path(__file__).with_name("screen.py")), name],
                check=True,
            )
            selected = np.load(work / "selected.npy", allow_pickle=False)
    snp = keep[selected]
    q = dosage[np.ix_(query, snp)].astype(np.float32)
    return x[:, selected], (q - mu[snp]) / sd[snp]


def _distances(dosage, train, query, xpc, qpc, rep):
    """Squared distances to the training set, with training-only standardization."""
    n = len(train)
    if rep == "PC128":
        x = np.vstack([xpc, qpc]).astype(np.float64)
        gram, norm, d = x @ x[:n].T, (x * x).sum(axis=1), x.shape[1]
    elif rep == "FullSNP":
        indices = np.r_[train, query]
        gram = np.zeros((len(indices), n))
        norm = np.zeros(len(indices))
        d = 0
        for j in range(0, dosage.shape[1], 4096):
            block = dosage[:, j : j + 4096][indices].astype(np.float64)
            mu, sd = block[:n].mean(axis=0), block[:n].std(axis=0)
            keep = sd > 0
            x = block[:, keep]
            x -= mu[keep]
            x /= sd[keep]
            d += x.shape[1]
            gram += x @ x[:n].T
            norm += np.einsum("ij,ij->i", x, x)
    else:
        raise ValueError(rep)
    gram *= -2
    gram += norm[:, None]
    gram += norm[:n]
    if d <= 0 or gram.min() < -1e-6 * d:
        raise ValueError("Invalid kernel distance")
    np.maximum(gram, 0.0, out=gram)
    np.fill_diagonal(gram, 0.0)
    return gram, d


def evaluate(dosage, train, query, target, xpc, qpc, state, winners, screen_python):
    """Evaluate eight configurations per model, or only the selected outer fits."""
    from lightgbm import LGBMRegressor
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.svm import SVR
    from threadpoolctl import threadpool_limits

    mean, sd = target.mean(), target.std()
    if not sd > 0:
        raise ValueError("Constant training target")
    y = (target - mean) / sd
    predictions = {}
    keys = [
        key
        for model in MODELS
        for key in candidate_grid(model)
        if winners is None or key == winners[model]
    ]

    def fit(key, model, x, q):
        model.fit(x, y)
        pred = model.predict(q) * sd + mean
        if pred.shape != query.shape or not np.isfinite(pred).all():
            raise ValueError("Invalid ML predictions")
        predictions[key if winners is None else key[0]] = pred

    inputs = {"PC128": (xpc, qpc)}
    if any(key[1] == "PC128_Lasso" for key in keys):
        a, b = _markers(dosage, train, query, target, screen_python)
        inputs["PC128_Lasso"] = (
            np.ascontiguousarray(np.column_stack((xpc, a))),
            np.ascontiguousarray(np.column_stack((qpc, b))),
        )
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for key in keys:
            model, rep, size, count = key
            if model == "RBF-SVR":
                continue
            kw = dict(random_state=state, learning_rate=0.05, n_estimators=count)
            if model == "GBoost":
                estimator = GradientBoostingRegressor(max_depth=size, loss="squared_error", **kw)
            else:
                estimator = LGBMRegressor(
                    num_leaves=size,
                    min_child_samples=20,
                    objective="regression",
                    deterministic=True,
                    force_col_wise=True,
                    n_jobs=1,
                    verbosity=-1,
                    **kw,
                )
            fit(key, estimator, *inputs[rep])
        for rep in ("PC128", "FullSNP"):
            svm = [key for key in keys if key[:2] == ("RBF-SVR", rep)]
            if not svm:
                continue
            distance, d = _distances(dosage, train, query, xpc, qpc, rep)
            for factor in sorted({key[3] for key in svm}):
                kernel = np.exp(distance * (-factor / d))
                for key in svm:
                    if key[3] == factor:
                        estimator = SVR(kernel="precomputed", C=key[2], epsilon=0.1, cache_size=256)
                        fit(key, estimator, kernel[: len(train)], kernel[len(train) :])
                del kernel
            del distance
    if len(predictions) != (24 if winners is None else 3):
        raise ValueError("Incomplete model grid")
    return predictions
