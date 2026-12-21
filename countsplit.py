"""Sparse RNA count splitting, migrated from the May spEnhance workflow."""

import numpy as np
from scipy import sparse


def countsplit(X, folds=2, epsilon=None, overdisps=None, random_state=None):
    """Partition a spot-by-gene count matrix into integer CSC matrices.

    epsilon gives positive fold probabilities. Per-gene overdisps are
    Dirichlet concentrations (infinity for Poisson splitting, zero for
    assignment to a single fold). An integer seed or Generator is accepted.
    """
    if not isinstance(folds, (int, np.integer)) or folds < 1:
        raise ValueError('folds must be a positive integer')
    uniform = np.full(folds, 1.0 / folds)
    probs = uniform if epsilon is None else np.asarray(epsilon, dtype=float)
    if (probs.shape != (folds,) or not np.all(probs > 0)
            or not np.isclose(probs.sum(), 1., atol=1e-8, rtol=0)):
        raise ValueError('epsilon must contain one positive probability per fold and sum to 1')
    equal = np.allclose(probs, uniform, atol=1e-12, rtol=0)
    if equal:
        probs = uniform

    if hasattr(X, 'to_numpy'):
        X = X.to_numpy()
    if not sparse.issparse(X):
        X = np.asarray(X)
    if X.ndim != 2 or X.dtype.kind not in 'biuf':
        raise ValueError('Expected a numeric spot-by-gene matrix')
    matrix = sparse.csc_matrix(X)
    data = matrix.data
    if (not np.isfinite(data).all() or (data < 0).any() or (data >= 2**63).any()
            or (data.dtype.kind == 'f' and not np.equal(data, np.floor(data)).all())):
        raise ValueError('Counts must be finite nonnegative integers in the int64 range')
    data = data.astype(np.int64, copy=False)
    n_genes = matrix.shape[1]
    dispersion = (np.full(n_genes, np.inf) if overdisps is None
                  else np.asarray(overdisps, dtype=float))
    if dispersion.shape != (n_genes,) or not np.all(dispersion >= 0):
        raise ValueError('Expected one nonnegative overdispersion per gene')

    rng = np.random.default_rng(random_state)
    if np.isinf(dispersion).all() and (equal or folds != 2):
        # Draw in the original CSC nonzero order, including genes outside
        # any later model selection. This preserves the May seed sequence.
        draws = rng.multinomial(data, probs).T
    else:
        draws = np.zeros((folds, len(data)), dtype=np.int64)
        for col, b in enumerate(dispersion):
            for i in range(matrix.indptr[col], matrix.indptr[col + 1]):
                n = data[i]
                if folds == 2 and not equal:
                    if b == 0:
                        first = n if rng.random() < probs[0] else 0
                    else:
                        p = probs[0] if np.isinf(b) else rng.beta(probs[0] * b, (1 - probs[0]) * b)
                        first = rng.binomial(n, p)
                    draws[:, i] = first, n - first
                else:
                    p = probs
                    if np.isfinite(b):
                        weights = (np.zeros(folds) if b == 0 else
                                   rng.gamma(b / folds if equal else b * probs, size=folds))
                        if weights.sum() == 0:
                            index = rng.integers(folds) if equal else rng.choice(folds, p=probs)
                            weights[index] = 1.
                        p = weights / weights.sum()
                    draws[:, i] = rng.multinomial(n, p)
    return [sparse.csc_matrix((values, matrix.indices, matrix.indptr), shape=matrix.shape, copy=True)
            for values in draws]
