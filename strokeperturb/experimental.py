"""Research helpers for the joint-holdout development experiments.

These functions expose individual model components. Construct training folds
and calibrate using inner out-of-fold predictions before applying to queries.
"""
import numpy as np


def _weights(target):
    _, idx, counts = np.unique(target, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[idx])


def cross_animal_reliability(centered_response, target, floor_fraction=0.5):
    """Positive-part same-target cross-animal agreement per gene.

    Supply within-animal-centred, target-masked TRAIN responses with one
    row per animal–target pair. The variance floor is estimated on TRAIN.
    """
    y = np.asarray(centered_response, dtype=float)
    target = np.asarray(target)
    if y.ndim != 2 or len(target) != len(y) or not np.isfinite(y).all():
        raise ValueError("Aligned finite training responses required")
    cross = np.zeros(y.shape[1])
    energy = np.zeros_like(cross)
    n = 0
    for t in np.unique(target):
        a = y[target == t]
        if len(a) < 2:
            continue
        sq = (a * a).sum(axis=0)
        cross += (a.sum(axis=0) ** 2 - sq) / (len(a) * (len(a) - 1))
        energy += sq / len(a)
        n += 1
    if n < 2 or floor_fraction < 0:
        raise ValueError("At least two repeated targets and a nonnegative floor required")
    positive = energy[energy > 0]
    if not len(positive):
        return np.zeros_like(energy)
    floor = np.median(positive) * floor_fraction
    return np.clip(cross / np.maximum(energy + floor, 1e-15), 0, 1)


def target_kernel_predict(train_similarity, query_similarity, centered_response,
                          train_target, penalty=0.1):
    """Target-macro kernel ridge with TRAIN-only centring.

    Supply positive-semidefinite TRAIN target similarities and query-to-TRAIN
    similarities, optionally including fixed control-expression interactions.
    """
    k = np.asarray(train_similarity, dtype=float)
    q = np.asarray(query_similarity, dtype=float)
    y = np.asarray(centered_response, dtype=float)
    w = _weights(train_target)
    if (k.shape != (len(w), len(w)) or q.ndim != 2 or q.shape[1] != len(w)
            or y.ndim != 2 or len(y) != len(w) or penalty <= 0
            or not all(np.isfinite(a).all() for a in (k, q, y))):
        raise ValueError("Invalid kernel inputs")
    col = w @ k
    grand = col @ w
    kc = k - (k @ w)[:, None] - col + grand
    qc = q - (q @ w)[:, None] - col + grand
    scale = w @ np.diag(kc)
    if scale <= 0:
        return np.zeros((len(q), y.shape[1]))
    alpha = np.linalg.solve(kc + np.diag(scale * penalty / w), qc.T).T
    return alpha @ (y - w @ y)


def subclass_tilt(profile, frequencies, target_indices):
    """Control-subclass abundance tilt for each target on a gene axis.

    Profile is subclass × gene, frequencies are subclass counts or proportions.
    Missing target indices can be encoded as -1.
    """
    p = np.asarray(profile, dtype=float)
    w = np.asarray(frequencies, dtype=float)
    idx = np.asarray(target_indices, dtype=int)
    if (p.ndim != 2 or w.shape != (len(p),) or w.sum() <= 0
            or (w < 0).any() or (idx >= p.shape[1]).any()):
        raise ValueError("Invalid subclass inputs")
    w = w / w.sum()
    expr = p[:, idx.clip(min=0)].T.copy()
    expr[idx < 0] = 0
    total = expr @ w
    delta = w[None, :] * (expr - total[:, None])
    return (delta / (total[:, None] + .05)) @ p, delta @ p


def fit_shared_response_weights(experts, truth, target, penalty=.75):
    """Fit a regularized combination on inner OOF predictions.

    Experts have shape population × expert × gene. This helper fits global
    coefficients on already masked responses. Conditional routing and
    within-animal centring require the full development protocol.
    """
    x = np.asarray(experts, dtype=float)
    y = np.asarray(truth, dtype=float)
    w = _weights(target)
    if (x.ndim != 3 or y.shape != (len(w), x.shape[2]) or len(x) != len(w)
            or penalty <= 0 or not np.isfinite(x).all() or not np.isfinite(y).all()):
        raise ValueError("Invalid inner OOF arrays")
    gram = np.einsum("neg,nfg,n->ef", x, x, w) / x.shape[2]
    rhs = np.einsum("neg,ng,n->e", x, y, w) / x.shape[2]
    return np.linalg.solve(gram + penalty * np.diag(gram.diagonal().clip(min=1e-15)), rhs)
