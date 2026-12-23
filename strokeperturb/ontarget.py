"""Fit and apply a single-gene response model to precomputed population means.

This exploratory module models the targeted gene itself. It is separate from
StrokePerturb's original masked downstream transcriptome prediction.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def _finite_vector(a, name):
    a = np.asarray(a, dtype=float)
    if a.ndim != 1 or not a.size or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a nonempty finite vector')
    return a


def fit(x, y, targets, *, scale, method='linear', alpha=1.0, gamma=1.0):
    """Fit a target-balanced linear or RBF ridge model using training rows only.

    x is matched-control expression of the target gene. y is treated expression
    minus the disjoint scoring-control expression of the same gene. Both arrays
    must use the same normalization and population aggregation.
    """
    if not isinstance(scale, str) or not scale.strip():
        raise ValueError('Provide the expression normalization and scale identifier')
    x, y = _finite_vector(x, 'x'), _finite_vector(y, 'y')
    targets = np.asarray(targets, dtype=str)
    if targets.ndim != 1 or len(x) != len(y) or len(x) != len(targets) or any(not a.strip() for a in targets):
        raise ValueError('x, y and nonempty target labels must have the same length')
    if method not in ('linear', 'rbf') or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError('method must be linear or rbf and alpha must be positive')
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError('gamma must be positive')
    _, inv, counts = np.unique(targets, return_inverse=True, return_counts=True)
    weights = 1.0 / counts[inv]
    weights /= weights.mean()
    x_mean = float(np.average(x, weights=weights))
    x_sd = float(np.sqrt(np.average((x - x_mean)**2, weights=weights)))
    if x_sd < 1e-12:
        x_sd = 1.0
    z = (x - x_mean) / x_sd
    y_mean = float(np.average(y, weights=weights))
    model = dict(format='strokeperturb-ontarget-v1', method=method, x_mean=x_mean,
                 x_sd=x_sd, y_mean=y_mean, alpha=float(alpha), gamma=float(gamma),
                 n_rows=len(x), n_targets=len(counts), expression_scale=scale)
    if method == 'linear':
        model['coefficient'] = float(np.sum(weights*z*(y-y_mean)) / (np.sum(weights*z*z) + alpha))
    else:
        sw = np.sqrt(weights)
        k = np.exp(-gamma * (z[:, None] - z[None, :])**2)
        coef = np.linalg.solve(sw[:, None]*k*sw[None, :] + alpha*np.eye(len(x)), sw*(y-y_mean))
        model['support'] = z.tolist()
        model['dual'] = (sw*coef).tolist()
    return model


def predict(model, x, *, scale):
    """Predict the treated-minus-control change from query control expression."""
    x = _finite_vector(x, 'x')
    if model.get('format') != 'strokeperturb-ontarget-v1':
        raise ValueError('Unsupported model format')
    if scale != model.get('expression_scale'):
        raise ValueError('Query expression scale must match the training scale identifier')
    z = (x-float(model['x_mean'])) / float(model['x_sd'])
    if model['method'] == 'linear':
        y = float(model['y_mean']) + float(model['coefficient'])*z
    elif model['method'] == 'rbf':
        support, dual = np.asarray(model['support']), np.asarray(model['dual'])
        y = float(model['y_mean']) + np.exp(-float(model['gamma'])*(z[:, None]-support[None, :])**2)@dual
    else:
        raise ValueError('Unsupported method')
    if not np.isfinite(y).all():
        raise ValueError('Prediction is not finite')
    return y


def _read_csv(path, columns):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not set(columns).issubset(reader.fieldnames):
            raise ValueError(f'CSV must include columns {columns}')
        rows = list(reader)
    if not rows:
        raise ValueError('CSV contains no rows')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('fit', help='Fit on training-only CSV with x,y,target columns')
    train.add_argument('input', type=Path)
    train.add_argument('model', type=Path)
    train.add_argument('--method', choices=('linear','rbf'), default='linear')
    train.add_argument('--scale', required=True, help='Identifier for normalization and scale used for x and y')
    train.add_argument('--alpha', type=float, default=1.0)
    train.add_argument('--gamma', type=float, default=1.0)
    query = sub.add_parser('predict', help='Predict from CSV with x column')
    query.add_argument('model', type=Path)
    query.add_argument('input', type=Path)
    query.add_argument('output', type=Path)
    query.add_argument('--scale', required=True, help='Same normalization and scale identifier used in fitting')
    args = parser.parse_args()
    if args.command == 'fit':
        rows = _read_csv(args.input, ('x','y','target'))
        model = fit([r['x'] for r in rows], [r['y'] for r in rows],
                    [r['target'] for r in rows], scale=args.scale, method=args.method,
                    alpha=args.alpha, gamma=args.gamma)
        with args.model.open('x', encoding='utf-8') as stream:
            json.dump(model, stream, indent=2, allow_nan=False)
            stream.write('\n')
    else:
        rows = _read_csv(args.input, ('x',))
        with args.model.open(encoding='utf-8') as stream:
            model = json.load(stream)
        y = predict(model, [r['x'] for r in rows], scale=args.scale)
        if 'predicted_change' in rows[0]:
            raise ValueError('Input already has a predicted_change column')
        with args.output.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) + ['predicted_change'])
            writer.writeheader()
            writer.writerows(dict(row, predicted_change=float(v)) for row, v in zip(rows, y))


if __name__ == '__main__':
    main()
