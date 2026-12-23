"""CSV interface for known-target transfer to held-out mice."""
import argparse
import csv
import json
from pathlib import Path

from .ontarget import _read_csv
from .target_reliability import fit, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    f = sub.add_parser('fit', help='Estimate variance components on training mice')
    f.add_argument('training', type=Path, help='CSV with mouse, target, x, y')
    f.add_argument('model', type=Path)
    f.add_argument('--scale', required=True)
    p = sub.add_parser('predict', help='Predict only for eligible new mice')
    p.add_argument('model', type=Path)
    p.add_argument('queries', type=Path, help='CSV with mouse, target, x')
    p.add_argument('output', type=Path)
    p.add_argument('--scale', required=True)
    args = parser.parse_args()
    if args.action == 'fit':
        rows = _read_csv(args.training, ['mouse', 'target', 'x', 'y'])
        model = fit(*([r[key] for r in rows] for key in ('x','y','target','mouse')),
                    scale=args.scale)
        encoded = json.dumps(model, allow_nan=False, indent=2)
        with args.model.open('x', encoding='utf8') as fp:
            fp.write(encoded + '\n')
        return
    model = json.loads(args.model.read_text(encoding='utf8'))
    rows = _read_csv(args.queries, ['mouse','target','x'])
    if {'y','predicted_change','support_mice'}.intersection(rows[0]):
        raise ValueError('Use a query-only file without fitted or observed responses')
    keys = [(r['mouse'],r['target']) for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError('Duplicate mouse-target query')
    yhat = predict(model, *([r[key] for r in rows] for key in ('x','target','mouse')),
                   scale=args.scale)
    with args.output.open('x', encoding='utf8', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=['mouse','target','x','support_mice','predicted_change'])
        writer.writeheader()
        for r, v in zip(rows, yhat):
            writer.writerow(dict(mouse=r['mouse'],target=r['target'],x=r['x'],
                                 support_mice=int(model['supports'][r['target']][0]),
                                 predicted_change=float(v)))


if __name__ == '__main__':
    main()
