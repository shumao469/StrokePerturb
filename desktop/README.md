# StrokePerturb Windows 64-bit

[Download the Windows executable](https://github.com/shumao469/StrokePerturb/releases/latest/download/StrokePerturb.exe)

## Scope

The desktop application predicts the targeted gene's own RNA change in a new
mouse for a target measured in at least two other training mice. It uses
precomputed population summaries. It does not predict unseen targets or a
whole-transcriptome response. The known-target endpoint differs from the
original joint-holdout transcriptome benchmark.

## Quick start

1. Download and run StrokePerturb.exe on 64-bit Windows. Python is not required.
2. In **使用指南 / Guide**, export synthetic CSV examples to an empty folder.
3. In **训练 / Train**, select the training CSV and a new model JSON filename.
4. In **预测 / Predict**, select the model, query CSV and a new output CSV filename.
5. Open the output folder from the application to inspect predictions.

Training CSV: `mouse,target,x,y`. Query CSV: `mouse,target,x`.
Use UTF-8 with a comma delimiter. The x value is mean per-nucleus
log1p(CP10K) target expression in NTC0. The training y value is treated mean
minus the disjoint NTC1 control mean on the same scale. Use matching brain
region, subclass, assay and control definitions across rows. Supply one row
per mouse–target pair and globally unique mouse identifiers. Query mice must
be absent from training. Each queried target requires at least two training
mice. Output includes `support_mice` and `predicted_change`.

Example data are synthetic and are provided for software checks. Model JSON
contains training mouse identifiers and target summaries. Store it securely.
Windows may display a SmartScreen warning for the unsigned executable.
The one-file application extracts runtime files into Windows TEMP while
running. To use another drive, set TEMP and TMP in a PowerShell session before
launching the executable from that session.

## Build and test

From the repository root, with 64-bit Python 3.11 or newer

```powershell
python -m pip install -e .
python -m pip install pyinstaller
powershell -ExecutionPolicy Bypass -File desktop/build.ps1
python -m unittest discover -s tests -v
```

The build writes `desktop/dist/StrokePerturb.exe`. Build caches stay under
`desktop/build-temp`. Source is in [desktop.py](desktop.py).
See [evaluation](../reproduce/known_target/README.md) for matched comparisons,
uncertainty and reproduction instructions.
