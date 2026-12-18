"""Dosage identity groups, Ward clustering and nested fold allocation."""

from hashlib import sha256

import numpy as np
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform


def products(dosage):
    """Blockwise genotype products, row sums and packed heterozygote indicators."""
    x = np.asarray(dosage)
    if x.ndim != 2 or not x.size or x.dtype.kind not in "iuf":
        raise ValueError("Expected an individual-by-marker dosage matrix")
    n, p = x.shape
    gram = np.zeros((n, n))
    total = np.zeros(n)
    hetero = np.empty((n, (p + 7) // 8), dtype=np.uint8)
    ids = [sha256() for _ in range(n)]
    for j in range(0, p, 4096):
        a = x[:, j : j + 4096]
        if not np.all((a == 0) | (a == 1) | (a == 2)):
            raise ValueError("Dosages must be complete and coded 0, 1 or 2")
        for key, row in zip(ids, np.ascontiguousarray(a, dtype=np.uint8)):
            key.update(row)
        block = np.ascontiguousarray(a, dtype=np.float32)
        gram += block @ block.T
        total += block.sum(axis=1)
        packed = np.packbits(a == 1, axis=1)
        hetero[:, j // 8 : j // 8 + packed.shape[1]] = packed
    return gram, total, hetero, np.array([key.hexdigest() for key in ids])


def scale(gram, total, hetero):
    # Constant heterozygous markers have no training variance.
    constant = np.unpackbits(np.bitwise_and.reduce(hetero, axis=0)).sum()
    den = total.mean() - 0.5 * gram.mean(axis=0).mean() - 0.5 * constant
    if not den > 0:
        raise ValueError("No segregating markers")
    return den


def _allocate(groups, count, tag, seed):
    labels, index, size = np.unique(groups, return_inverse=True, return_counts=True)
    if len(labels) < count:
        raise ValueError("Not enough distinct groups for this split")
    digest = sha256(f"{seed}:{tag}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    order = np.lexsort((rng.permutation(len(labels)), -size))
    mass = np.zeros(count, dtype=int)
    partition = np.empty(len(labels), dtype=int)
    for i in order:
        f = rng.choice(np.flatnonzero(mass == mass.min()))
        partition[i] = f
        mass[f] += size[i]
    return partition[index]


def _check(groups, folds, count):
    if folds.dtype.kind not in "iu" or set(folds) != set(range(count)):
        raise ValueError(f"Expected integer fold IDs from 0 to {count - 1}")
    if sum(len(np.unique(groups[folds == i])) for i in range(count)) != len(np.unique(groups)):
        raise ValueError("A group crosses a fold boundary")


def nested_folds(
    geometry,
    protocol,
    *,
    clusters=None,
    n_clusters=25,
    seed=20261207,
    cohort="cohort",
    outer=None,
    inner=None,
):
    """Use preassigned folds or balance whole groups without access to outcomes."""
    gram, total, hetero, identities = geometry
    n = len(total)
    if protocol == "random":
        if clusters is not None:
            raise ValueError("Explicit GRM clusters require grouped validation")
        groups = identities
    elif protocol == "grouped":
        if clusters is None:
            if not 5 <= n_clusters <= len(np.unique(identities)):
                raise ValueError("Invalid cluster count")
            diagonal = gram.diagonal()
            d = diagonal[:, None] + diagonal - 2 * gram
            d = np.sqrt(d / scale(gram, total, hetero))
            tree = linkage(squareform(d), method="ward")
            groups = cut_tree(tree, n_clusters=n_clusters).ravel()
        else:
            groups = np.asarray(clusters)
            if groups.shape != (n,) or groups.dtype.kind not in "iuUS":
                raise ValueError("Provide a complete cluster label vector")
        if len(np.unique(np.rec.fromarrays([identities, groups]))) != len(np.unique(identities)):
            raise ValueError("Identical dosages have conflicting cluster labels")
    else:
        raise ValueError("Unknown validation protocol")
    if (outer is None) != (inner is None):
        raise ValueError("Provide both assignment arrays")
    if outer is None:
        outer = _allocate(groups, 5, f"{cohort}:outer", seed)
        inner = np.full((n, 5), -1, dtype=int)
        for k in range(5):
            keep = outer != k
            inner[keep, k] = _allocate(groups[keep], 3, f"{cohort}:outer{k}:inner", seed)
    outer, inner = np.asarray(outer), np.asarray(inner)
    if outer.shape != (n,) or inner.shape != (n, 5):
        raise ValueError("Expected outer[n] and inner[n,5]")
    _check(groups, outer, 5)
    for k in range(5):
        keep = outer != k
        if np.any(inner[~keep, k] != -1):
            raise ValueError("Outer test rows must have inner label -1")
        _check(groups[keep], inner[keep, k], 3)
    return outer, inner
