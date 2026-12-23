# Target-gene response models

This experimental module estimates the population-level RNA change of the perturbed gene itself. Its endpoint differs from the original StrokePerturb downstream-gene evaluation, where the target gene is masked. It implements standard target-balanced linear ridge and radial-basis kernel ridge models. These methods are separate from the original low-rank and composition branches. No fitted weights or published performance claims are included.

Provide a training CSV with `target`, `x`, and `y` columns. `x` is the target gene's expression in the matched input control. `y` is the treated population's expression of that gene minus the expression in a separate matched scoring control. Supply training observations only. For a new-animal and new-target evaluation, exclude the test animal and target from all fitting and hyperparameter selection. Build input and scoring controls from disjoint observations. Query RNA from treated or scoring-control populations must not enter fitting or query features.

`x` and the expression quantities used to construct `y` must use the same gene axis, aggregation, normalization and numerical scale. Provide a descriptive `--scale` identifier at fitting and repeat it at prediction. Matching text checks metadata consistency, but cannot verify that the actual values were processed identically. Save and audit the split, control identities and preprocessing alongside the model.

The code does not perform train/test splitting or automatic hyperparameter selection. Select hyperparameters only within training data, then fit once and freeze before accessing held-out outcomes. Compare the same inputs with an appropriate linear and no-change reference. Average losses per target before averaging across targets when reproducing the reported target-balanced metric.

```shell
python -m strokeperturb.ontarget fit training.csv model.json --method linear --alpha 1 --scale "population-log1p-v1"
python -m strokeperturb.ontarget predict model.json queries.csv predictions.csv --scale "population-log1p-v1"
```

For kernel ridge, choose `--method rbf` and set `--gamma`. Models are JSON data, not pickled Python objects. The model contains training support values and fitted coefficients for the RBF method, so handle it as potentially sensitive data. Output files are created exclusively and existing files are not overwritten. These models do not establish recovery of downstream gene responses, therapeutic effects or stroke-specific efficacy.
