"""A training-only variance-components estimator for repeated perturbation targets."""
import numpy as np
from .target_pooling import fit_pool, support, _vector


def fit(x, y, target, mouse, *, scale):
    """Estimate one noise scale and one random slope variance on training animals.

    Uses one row per target and mouse, not one row per nucleus. x is the mean
    expression in input controls; y is treated minus separate scoring controls.
    Each repeated target contributes once to each moment sum. The two positive
    variance components are working assumptions, not biological measurements.
    """
    x = _vector(x, 'control', positive=True)
    y = _vector(y, 'change')
    model = fit_pool(x, y, target, mouse, np.zeros(len(x)), scale=scale)
    names, idx, n = np.unique(target, return_inverse=True, return_counts=True)
    keep = n >= 2
    if not keep.any():
        raise ValueError('Repeated training targets are required')
    xb = np.bincount(idx, weights=x)/n
    r = y - model['beta']*x
    rb = np.bincount(idx, weights=r)/n
    vs = np.bincount(idx, weights=(r-rb[idx])**2)[keep]/(n[keep]-1)
    xb = xb[keep]
    if np.sum(xb**2) <= 0:
        raise ValueError('Positive control expression required in training repeats')
    noise = vs.sum()/xb.sum()
    between = np.maximum(0., np.sum(rb[keep]**2 - vs/n[keep])/np.sum(xb**2))
    return dict(**model, format='strokeperturb-repeat-moments-v1',
                noise=float(noise), between=float(between),
                repeated_targets=int(keep.sum()))


def predict(model, x, target, mouse, *, scale):
    """Transfer known-target response to mice excluded from training."""
    if model.get('format') != 'strokeperturb-repeat-moments-v1':
        raise ValueError('Model format mismatch')
    x = _vector(x, 'control', positive=True)
    n, xb, yb, _ = support(model, target, mouse, scale=scale).T
    if len(n) != len(x):
        raise ValueError('Query sizes differ')
    beta, between, noise = model['beta'], model['between'], model['noise']
    denom = n*xb*between + noise
    weight = np.divide(n*x*between, denom, out=np.zeros_like(x), where=(denom>0)&(xb>0))
    return beta*x + weight*(yb-beta*xb)
