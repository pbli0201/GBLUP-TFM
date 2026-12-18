"""Training-only Lasso screen used for the PC128_Lasso tree inputs."""

from pathlib import Path
import sys
import warnings

import numpy as np


def select_markers(x, target):
    from skglm import Lasso
    from sklearn.exceptions import ConvergenceWarning

    target = np.asarray(target, dtype=np.float32)
    high = float(np.max(np.abs(x.T @ (target - target.mean()))) / len(target))
    if not np.isfinite(high) or high <= 0:
        raise ValueError("No usable marker correlations in this training split")
    estimator = Lasso(warm_start=True, tol=1e-4, max_iter=1000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for ratio in (0.2, 0.04, 0.01):
            estimator.set_params(alpha=ratio * high)
            estimator.fit(x, target)
            active = np.flatnonzero(estimator.coef_)
            if len(active) >= 128:
                break
    order = np.lexsort((active, -np.abs(estimator.coef_[active])))
    return active[order[:128]]


if __name__ == "__main__":
    # The screen can run in a separate Python environment from the tree learners.
    folder = Path(sys.argv[1])
    a = np.load(folder / "x.npy", allow_pickle=False, mmap_mode="c")
    b = np.load(folder / "target.npy", allow_pickle=False)
    np.save(folder / "selected.npy", select_markers(a, b), allow_pickle=False)
