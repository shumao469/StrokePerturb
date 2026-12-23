# Known-target response in a held-out mouse

The estimator predicts the perturbed gene's own RNA change in an additional
mouse, when the same target is measured in at least two training mice. Input
expression is calculated from one non-targeting control split. The observed
response subtracts a disjoint control split from treated expression. See
[input and usage](../../docs/repeated_target.md).

| Evaluation | Pairs | Model MSE | Four-input ridge MSE | Reduction |
| --- | ---: | ---: | ---: | ---: |
| Three source-group holdouts, 26 mice and 147 targets | 1,140 | 0.00751603 | 0.00772773 | 2.74% |
| Leave one mouse out, 19 mice and 120 targets | 672 | 0.00937929 | 0.00961864 | 2.49% |
| Leave one mouse out, cortical subset of 18 mice and 85 targets | 384 | 0.00934088 | 0.00980623 | 4.75% |

Within each eligible target, squared errors are averaged across mice, and
target means are then averaged equally. Four-input ridge uses query control
expression, mean training response, mean training control expression, and
the number of supporting training mice. Its penalty is selected in training
folds, and training-row target summaries exclude that row's mouse.

The studies share mice and are development analyses. The three-source-group
95% fixed-prediction cluster bootstrap interval for percentage MSE reduction
relative to four-input ridge is 0.63–4.96% by mouse and −0.37–5.96% by
target. The prespecified criterion of a gain stably above 1% is not established.
The target-gene task does not establish unseen-target, downstream whole-gene,
stroke tissue or treatment-response prediction performance.

## Replay the frozen predictions

The development summaries, identifiers and fitted model remain local. Given
access to the frozen `blocks` directory containing `combined.csv`,
`choices.json` and `predictions.csv`, install the reproduction dependencies
and run

```bash
python -m pip install -e ".[reproduce]"
python reproduce/known_target/replay.py /path/to/local/blocks
```

The script refits the model and the four-input ridge reference for each
source group, using the saved inner-fold ridge penalties. It verifies all
1,140 predictions within 1e-12 and reports target-weighted MSE. It does not
repeat penalty selection or establish an independent test. The frozen external
evaluation is outside this replay.
