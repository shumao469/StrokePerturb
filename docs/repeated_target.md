# Predicting the targeted gene in an additional mouse

This experimental module predicts a population mean RNA change for a target
already measured in at least two other mice. One row represents one mouse
and one perturbation target. Use a single population definition, gene axis,
assay and normalization throughout. Keep the animal IDs unique across sources.

## Input

Training CSV columns are `mouse,target,x,y`. Query CSV columns are
`mouse,target,x`. For each target, x is its mean expression among matched
non-targeting controls in split 0. The training response y is mean expression
among treated nuclei minus mean expression in disjoint control split 1.
The example uses the mean of per-nucleus log1p counts per 10,000. The
`--scale` string checks the identifier supplied by the caller. Verify the
matching, nuclear partitions and units before computing the input summaries.

## Usage

From the repository root with NumPy installed, run

```sh
python -m strokeperturb.repeated_target fit training.csv model.json --scale mean-log1p-CP10K
python -m strokeperturb.repeated_target predict model.json queries.csv predictions.csv --scale mean-log1p-CP10K
```

The model contains training animal identifiers and target summaries. Treat
it like the source study data. Output files are created exclusively.
The predictor rejects an animal used for fitting, insufficient target support,
duplicated mouse–target rows, missing scale and nonfinite input. A previously
unseen target requires a separate evaluation such as [the univariate benchmark](ontarget.md).
Predictions refer only to the targeted gene. The original masked downstream
transcriptome task remains separate.

## Estimator

Fit a nonpositive proportional slope β on the training mice with equal weight
per target and constrain it to [−1, 0]. Write r = y − βx. For each repeated
training target, compute the number n of supporting animals, the mean control
expression X, mean residual R and sample residual variance V. The moment
estimates use all targets with at least two mice.

```text
noise   = sum(V) / sum(X)
between = max(0, sum(R² − V/n) / sum(X²))
ŷ       = βx + n x between R / (n X between + noise)
```

The correction is zero for X = 0 or a zero denominator. A target with
weaker replicated evidence has less influence on the predicted slope.
This working model assumes that within-target variance scales with expression
and that residual variation between targets scales with squared expression.
It estimates these coefficients from training animals without a tuning grid.
The alternative grid-based implementation in `target_pooling.py` requires
training-only grouped parameter selection.

## Evaluation

For new mice, hold out each mouse or a complete source group before fitting.
Evaluate every eligible target, then average the per-target mean squared errors.
Use the same support observations for the linear and kernel comparisons.
For a learned support-based comparator, build each training example using the
other training mice as support. Inspect both animal and target sensitivity.
The development checks are exploratory and share data across analyses.
