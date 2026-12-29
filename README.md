# StrokePerturb

**Animal-level transcriptomic perturbation prediction for stroke research**

StrokePerturb asks whether a model can recover the direction and magnitude of
an RNA response when both the animal and the perturbation target are held out.
It evaluates population-level responses using matched control RNA and target
descriptors. Mouse brain Perturb-seq provides the joint-holdout benchmark.
Separately measured stroke profiles provide tissue and intervention context
for future tests in injured brain.

![StrokePerturb model architecture](docs/strokeperturb-overview.svg)

[Model specification](docs/model.md) · [Results and source tables](reproduce/results/README.md) · [Reproduction guide](reproduce/README.md) · [Windows download](https://github.com/shumao469/StrokePerturb/releases/latest/download/StrokePerturb.exe)

## What the work contributes

- **Animal and target holdouts.** Each query represents an animal–target
  population. Joint splits exclude both identities from fitting. Disjoint
  non-targeting control subsets provide query context and the measured contrast.
- **Interpretable response components.** A low-rank response and full-gene
  composition-associated and residual RNA terms are calibrated within training
  folds. Matched references test which components contribute to prediction.
- **Response-sensitive evaluation.** Target-weighted mean squared error is
  accompanied by amplitude, signed cosine, gene ranking and cross-mouse
  agreement. This distinguishes a reduction in error from recovery of the
  measured response.
- **A complementary repeated-target task.** When a target has been measured
  in other animals, a separate estimator uses those replicates to predict the
  targeted gene's own response in a new mouse.

## Results at a glance

| Task | Comparison and scope |
| --- | --- |
| Mouse brain, joint holdout | In 56 populations from two mice and 40 targets, the calibrated forecast matched the same-input full-gene reference. Median predicted-to-observed RMS amplitude was 0.103% and median gene-wise cosine was −0.0012. |
| Known-target transfer | Across three source-group holdouts, 26 mice, 147 targets and 1,140 eligible pairs, target-weighted MSE fell by 2.74% versus four-input ridge. These are same-study development results with measured target support. |
| K562 gene pairs | Fitted linear ridge reduced MSE by 29.8% relative to adding measured single-gene effects across 131 held-out pairs. The rank-16 adaptation selected the ridge forecast. |
| A549 drug pairs | Fitted linear regression gave the lowest mean error among evaluated methods across seven held-out pairs with measured single-agent responses. |

The nested mouse block overlaps the canonical development set. The known-target
analysis uses a different endpoint and measured support for the same target.
See [aggregate results](reproduce/results/README.md) and
[known-target uncertainty and replay](reproduce/known_target/README.md).

## Reproduce a first result

Use Python 3.11 or newer from the repository root. The synthetic demo and tests
run locally on CPU.

```bash
git clone https://github.com/shumao469/StrokePerturb.git
cd StrokePerturb
python -m pip install -e .
python -m strokeperturb demo
python -m unittest discover -s tests -v
```

For the manuscript comparisons, use the [reproduction guide](reproduce/README.md).
It lists public data sources, input requirements, commands and figure mappings.
The [joint-holdout guide](reproduce/joint_holdout/README.md) specifies the
ordered scored arrays required for numerical replay. The
[known-target guide](reproduce/known_target/README.md) describes replay from
the local frozen development blocks. Aggregate tables are available directly
in the repository.

## Known-target response in a held-out mouse

The [repeated-target estimator](docs/repeated_target.md) uses matched control
expression and responses measured for the same target in at least two
training mice. It predicts the targeted gene's own RNA change for a new
mouse. The following commands fit the variance-component estimator and
predict a query CSV, using mean per-nucleus log1p counts per 10,000 as the
declared input scale.

```bash
python -m strokeperturb.repeated_target fit training.csv model.json --scale mean-log1p-CP10K
python -m strokeperturb.repeated_target predict model.json queries.csv predictions.csv --scale mean-log1p-CP10K
python -m unittest discover -s tests -v
```

In a same-study development comparison involving 26 mice, 147 previously
measured targets and 1,140 eligible mouse–target pairs, target-weighted MSE
was 0.007516 for the estimator and 0.007728 for four-input ridge using the
same support information, a reduction of 2.74%. A related leave-one-mouse-out
analysis of 19 overlapping mice gave a 2.49% reduction. The 95% fixed-prediction
cluster-resampling interval for the three-group comparison was 0.63% to
4.96% by mouse and −0.37% to 5.96% by target. These analyses share animals
and are development evaluations. They do not establish an independently
validated gain or stable improvement exceeding 1%.

The target-gene task has a different endpoint and training information from
the masked transcriptome-wide joint animal–target holdout. See the
[development comparison and replay instructions](reproduce/known_target/README.md)
and the [joint-holdout diagnostics](reproduce/joint_holdout/README.md)
for evaluation details.

## Windows desktop

[Download StrokePerturb.exe for Windows 64-bit](https://github.com/shumao469/StrokePerturb/releases/latest/download/StrokePerturb.exe) — no Python installation required.

The desktop application trains and predicts from CSV files.
The source, build command and synthetic examples are in
[desktop](desktop/README.md). The executable runs locally without a separate
Python installation.

## Installation

Python 3.11 or later. The core and reproduction scripts run on CPU.

```bash
git clone https://github.com/shumao469/StrokePerturb.git
cd StrokePerturb
python -m pip install -e .
```

The joint-holdout diagnostics use NumPy. Install the public replay dependencies with `python -m pip install -e ".[reproduce]"`.

## Streamlit dashboard

Run the research dashboard locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

The dashboard explores aggregate joint-holdout development results and supports
component calibration, prediction and scoring. The 19 experimental configurations
remain separate from the default model. See the [deployment guide](docs/streamlit.md)
and [development results](reproduce/results/development_screen.json).
Experimental component helpers for cross-animal reliability, target-kernel regression, subclass tilts and shared weighting are in `strokeperturb.experimental`. These helpers require independently constructed training folds and do not reproduce the complete screening pipeline on their own.
Cloud uploads are processed on the server. Use local execution for restricted data.

## Model input

The command-line interface accepts `.npz` files containing aligned response components. Each row represents one animal–target population.

| Key | Content |
| --- | --- |
| `source`, `target` | Unicode animal and target identifiers, one pair per row |
| `genes` | Ordered Unicode gene identifiers, shared across all component arrays |
| `background`, `U`, `C`, `W` | Population × gene matrices for the reference, low-rank response, composition-associated change and residual RNA change |
| `truth` | Observed RNA change on the same axes. Supply it for calibration and scoring. The prediction input omits this key. |

In the original assay, separate halves of matched non-targeting controls serve the query and evaluation stages. Full replay of the original mouse checkpoint requires its scope-specific upstream inputs and audit workflow. See the [model specification](docs/model.md) for data shapes, control construction, and endpoint definitions.


## Features

- Joint holdout by animal and perturbation target.
- C/W training-label decomposition, fixed linear residual kernels and rank-16 response projection.
- Inner-fold calibration of `B + (1 − λ)aU + λ(bC + cW)` and comparison with the strongest single response family selected on those folds.
- Target-macro MSE for downstream and within-animal-centred responses, with the perturbed gene masked.

## Calibrate, predict and score

Build the inner component bundle from out-of-fold predictions restricted to outer training data. Freeze the calibration before applying it to the outer query. The scorer rebuilds the fixed forecast from the same outer components and calibration, then evaluates it against the supplied truth.

```bash
strokeperturb calibrate inner_oof.npz calibration.json
strokeperturb predict outer_components.npz forecasts.npz --calibration calibration.json
strokeperturb score outer_with_truth.npz scores.json --calibration calibration.json
```

## Python example

This synthetic example holds out one animal and two targets. The arrays illustrate the API using precomputed components.

```python
import numpy as np
from strokeperturb import apply_calibration, calibrate_inner, score_outer

genes = ["A", "B", "C", "D", "marker"]
zero = np.zeros((2, len(genes)))
w = zero.copy()
w[:, -1] = [-1, 1]

inner = {"background": zero, "U": zero, "C": zero, "W": w}
frozen = calibrate_inner(0.5 * w, inner, ["train"] * 2, ["A", "B"], genes)

outer = {**inner, "W": 2 * w}
axes = (["test"] * 2, ["C", "D"], genes)
forecasts = apply_calibration(outer, *axes, frozen)
report, _ = score_outer(w, outer, *axes, frozen)

print(forecasts["candidate"].shape)
print(report["scores"]["candidate"])
```

## Benchmarks

Run `python -m strokeperturb demo` for a CPU example. The [aggregate benchmark tables](reproduce/results/README.md) give the reported scores and the [reproduction guide](reproduce/README.md) gives input requirements and commands.

| Benchmark | Main comparison |
| --- | --- |
| Mouse brain, out-of-fold development | Animal, target and joint holdouts for masked transcriptome-wide responses. |
| Mouse brain, nested joint holdout | Matched full-gene response evaluation with both animals and targets held out. |
| Norman K562 gene pairs | A fitted linear correction lowered MSE by 29.8% versus summing the measured constituent responses. |
| ComboSciPlex A549 drug pairs | With measured constituent responses, the fitted linear reference gave the lowest mean MSE across seven held-out pairs. |

The nested block shares populations with the mouse development benchmark. The [joint-holdout diagnostics](reproduce/joint_holdout/README.md) use the frozen predictions and their paired measurements to check response magnitude, direction, ranking and cross-mouse agreement.

## Public data replays

| Dataset | Workflow |
| --- | --- |
| Norman K562 · GSE133344 | Whole-pair genetic perturbation prediction with measured singles and no-change, additive and linear baselines |
| ComboSciPlex A549 · GSE206741 | Held-out drug-pair prediction with same-input fitted linear and C/W comparisons |
| Lrg1 · GSE245386 | Measured animal-level KO–WT expression contrast after stroke |
| ISP · GSE168934 | Measured animal-level post-stroke ISP versus GEO-labelled control expression contrast |
| H9 · GSE75748 | Endpoint-only interpolation of group mean expression at intermediate time points |

The cell-line workflows fit within their own assays. The Lrg1 and ISP workflows summarize observed expression, and the H9 workflow evaluates a fixed interpolation rule.

## Citation and contact

When referring to the software, cite the [StrokePerturb repository](https://github.com/shumao469/StrokePerturb) and the commit used. Cite the original studies for any data or derived results using the references in the [reproduction guide](reproduce/README.md).

Copyright, Fudan University, Xulab. shumaoxu@fudan.edu.cn

Use [GitHub Issues](https://github.com/shumao469/StrokePerturb/issues) for questions and reproducibility reports.

[Project illustration](https://github.com/user-attachments/assets/e9ae24e1-55e5-4297-8762-18919caefb94)



