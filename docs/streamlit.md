# Streamlit dashboard

The dashboard provides an aggregate benchmark explorer and tools for applying,
calibrating and scoring aligned component predictions.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Community Cloud

Connect the repository to Streamlit Community Cloud and create an app using
`shumao469/StrokePerturb`, branch `main`, and entrypoint `streamlit_app.py`.
The root requirements file supplies dependencies. See the
[deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy).

## Inputs and interpretation

Prediction accepts an NPZ with exactly `source`, `target`, `genes`,
`background`, `U`, `C`, and `W`. Calibration and scoring additionally
require `truth`. Source and target identify unique population pairs. Matrices
share the ordered gene axis. Calibration requires inner out-of-fold components.
Outer scoring uses a previously frozen calibration.

The benchmark explorer reports aggregate historical development results.
The 19 experimental configurations reused the same 462 populations and none
exceeded the historical strong references on both endpoints by 1%. The
independent external test remains sealed. Experimental results do not change
the default model or its calibration.

Cloud uploads are processed on the server. Use only data authorized for that
environment. Run locally for restricted datasets. The dashboard does not verify
the provenance of uploaded splits or construct the upstream response components.
