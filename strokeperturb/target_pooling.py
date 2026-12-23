"""Single-target RNA response prediction using disjoint biological controls.

Inputs are normalized population summaries. Fit / parameter selection must take
place inside each training fold. The known-target estimator requires other
animals with measured changes for the same target. It never imputes these
measurements from the query. This is separate from downstream gene prediction.
"""
from __future__ import annotations

import numpy as np


def _vector(values, name, *, positive=False):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f'{name} must be a finite nonempty vector')
    if positive and np.min(x) < 0:
        raise ValueError(f'{name} must be nonnegative')
    return x


def _ids(values, n, name):
    a = np.asarray(values, dtype=object)
    if a.shape != (n,) or any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in a):
        raise ValueError(f'{name} must contain one nonempty string identifier per row')
    return a.astype(str)


def _scale(scale):
    if not isinstance(scale, str) or not scale.strip():
        raise ValueError('Specify normalization and population scale')
    return scale


def fit_loss(feature, y, target, *, scale, variance=None):
    """Fit a target-balanced, nonpositive slope on a nonnegative control feature.

    Use the same feature transform for queries. A variance vector, if supplied,
    is computed on input controls and downweights heterogeneous populations.
    """
    x = _vector(feature, 'feature', positive=True)
    y = _vector(y, 'change')
    if len(x) != len(y):
        raise ValueError('Inputs must be aligned')
    names = _ids(target, len(x), 'target')
    _, idx, n = np.unique(names, return_inverse=True, return_counts=True)
    w = 1.0 / n[idx]
    if variance is not None:
        v = _vector(variance, 'variance', positive=True)
        if v.shape != x.shape:
            raise ValueError('Variance length mismatch')
        w /= v + 0.01
    denom = np.dot(w*x, x)
    beta = np.clip(np.dot(w*x, y) / denom, -1, 0) if denom > 0 else 0.
    return dict(scale=_scale(scale), beta=float(beta))


def predict_loss(model, feature, *, scale):
    """Apply a fitted slope to control features on the same scale."""
    if model['scale'] != _scale(scale):
        raise ValueError('Scale mismatch')
    return model['beta'] * _vector(feature, 'feature', positive=True)


def fit_pool(x, y, target, mouse, variance, *, scale):
    """Summarize one training row per mouse and target, including target repeats.

    x is target expression in control split 0. y is measured treated expression
    minus control split 1. variance is computed on split 0. No labels from the
    query animal may be used in the fit.
    """
    x = _vector(x, 'control', positive=True)
    y = _vector(y, 'change')
    v = _vector(variance, 'variance', positive=True)
    if not (len(x) == len(y) == len(v)):
        raise ValueError('Inconsistent training vectors')
    t = _ids(target, len(x), 'target')
    m = _ids(mouse, len(x), 'mouse')
    if len(set(zip(m,t))) != len(m):
        raise ValueError('Only one observation per mouse and target is permitted')
    fitted = fit_loss(x, y, t, scale=scale)
    labels, idx, counts = np.unique(t, return_inverse=True, return_counts=True)
    def avg(z):
        return np.bincount(idx, weights=z) / counts
    means = np.column_stack([counts, avg(x), avg(y), avg(v)])
    return dict(**fitted, mice=sorted(set(m.tolist())),
                supports={str(k): a.tolist() for k,a in zip(labels,means)})


def support(model, target, mouse, *, scale):
    """Return support count and means of x, response and NTC0 variance."""
    if model['scale'] != _scale(scale):
        raise ValueError('Scale mismatch')
    t = _ids(target, len(target), 'target')
    m = _ids(mouse, len(t), 'mouse')
    if set(m).intersection(model['mice']):
        raise ValueError('Query mouse appears in training data')
    if any(k not in model['supports'] or model['supports'][k][0] < 2 for k in t):
        raise ValueError('Require at least two other mice per target')
    return np.array([model['supports'][k] for k in t], dtype=float)


def predict_pool(model, x, target, mouse, *, scale, prior, relative, variable_noise):
    """Partially pool each training-target residual around the global slope.

    prior is the effective number of supporting animals at unit expression
    and (if variable_noise) reference NTC0 variance 0.1. Choose parameters
    on grouped training folds only. Increasing prior increases shrinkage.
    """
    if not np.isfinite(prior) or prior <= 0:
        raise ValueError('Use a positive finite prior')
    x = _vector(x, 'control', positive=True)
    n, xb, yb, vb = support(model, target, mouse, scale=scale).T
    if len(x) != len(n):
        raise ValueError('Query sizes differ')
    q = prior * ((vb + 0.01) / 0.1 if variable_noise else 1.)
    beta = model['beta']
    if relative:
        gain = n * xb * x / (n * xb**2 + q)
    else:
        gain = n / (n + q)
    return beta*x + gain*(yb - beta*xb)
