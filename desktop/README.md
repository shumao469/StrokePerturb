# StrokePerturb Windows desktop

The desktop tool fits and applies the known-target estimator. It accepts
population summaries from a consistent assay, brain region, cell subclass,
control design and normalization. Predictions describe the perturbed gene's
own RNA response in a new mouse for a target measured in at least two other
training mice.

## Run

Double-click `StrokePerturb.exe`. On **Train**, select a CSV with columns
`mouse,target,x,y` and a new model JSON path. On **Predict**, select the
model, a CSV with `mouse,target,x`, and a new output CSV path.

The input `x` is the mean of per-nucleus log1p counts per 10,000 in the
NTC0 control subset. The training `y` is the treated mean minus the
mean from the disjoint NTC1 control subset, on the same scale. Use unique
animal identifiers across all training and query sources. The application
rejects duplicate queries, overlapping training mice and targets with fewer
than two training animals.

The `examples` folder contains artificial data for an interface check.
Train a model on `synthetic_training.csv`, then predict
`synthetic_queries.csv`. The numbers are synthetic and are not a benchmark.
The Windows executable runs without a separate Python installation. Its
temporary files use the Windows TEMP directory while it is running. Set
`TEMP` and `TMP` to a writable drive before launch when needed.

## Build on Windows

From the repository root, use 64-bit Python 3.11 or newer

```powershell
python -m pip install -e .
python -m pip install pyinstaller
powershell -ExecutionPolicy Bypass -File desktop/build.ps1
```

The output is `desktop/dist/StrokePerturb.exe`. Run the package tests with
`python -m unittest discover -s tests -v`. See
[known-target evaluation](../reproduce/known_target/README.md) for the study
design and performance. The trained model includes training-mouse IDs and
target statistics, so handle model files as research data.
