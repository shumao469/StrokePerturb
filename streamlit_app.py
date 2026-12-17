"""StrokePerturb research dashboard. Uploaded data remain in the running session."""
from pathlib import Path
import json
import io

import numpy as np
import pandas as pd
import streamlit as st

from strokeperturb import apply_calibration, calibrate_inner, score_outer
from strokeperturb.diagnostics import response_diagnostics

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="StrokePerturb", layout="wide")
st.title("StrokePerturb")
st.caption("Transcriptomic response prediction · research use")
bench, predict, score = st.tabs(["Benchmark explorer", "Component prediction", "Calibration and scoring"])

with bench:
    st.subheader("Joint animal and target holdout")
    st.write("Historical development data: 7 mice, 156 targets, 462 populations and 19,070 genes.")
    data = json.loads((ROOT / "reproduce/results/development_screen.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(data["models"])
    st.caption("Exploratory comparisons on reused development data. Independent external outcomes remain sealed.")
    selected = st.multiselect("Model families", sorted(df["family"].unique()), default=sorted(df["family"].unique()))
    shown = df[df.family.isin(selected)]
    st.dataframe(shown, hide_index=True, use_container_width=True)
    if not shown.empty:
        st.subheader("MSE gain against historical strong references (%)")
        st.bar_chart(shown.set_index("model")[["raw_gain_pct", "centred_gain_pct"]])
    st.info("The prespecified improvement threshold is 1%. All 19 new configurations fell below the historical strong references.")
    st.caption("Amplitude is the median paired predicted-to-observed RMS ratio. Cosine excludes zero vectors. "
               "Centre within animal and outer fold. Historical references differ by endpoint.")
    st.json(data["notes"], expanded=False)

def load_npz(upload, truth=False):
    keys = {"source", "target", "genes", "background", "U", "C", "W"}
    if truth:
        keys.add("truth")
    with np.load(io.BytesIO(upload.getvalue()), allow_pickle=False) as z:
        if set(z.files) != keys:
            raise ValueError("Required keys: " + ", ".join(sorted(keys)))
        arrays = {k: z[k] for k in keys}
    heads = {k: arrays[k] for k in ("background", "U", "C", "W")}
    return heads, [arrays[k] for k in ("source", "target", "genes")], arrays.get("truth")

with predict:
    st.subheader("Apply frozen component weights")
    st.write("Upload aligned component predictions and a calibration JSON. The component NPZ contains source, target, genes, background, U, C and W.")
    upload = st.file_uploader("Query components (.npz)", type="npz", key="query")
    cal = st.file_uploader("Frozen calibration (.json)", type="json", key="frozen")
    if upload and cal and st.button("Apply calibration"):
        try:
            heads, axes, _ = load_npz(upload)
            result = apply_calibration(heads, *axes, json.loads(cal.getvalue()))
            out = io.BytesIO()
            np.savez_compressed(out, **result, source=axes[0], target=axes[1], genes=axes[2])
            st.success("Prediction generated.")
            st.download_button("Download forecasts", out.getvalue(), "forecasts.npz")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            st.error(str(exc))

with score:
    st.subheader("Calibrate on inner out-of-fold data")
    st.write("Upload an NPZ with the same component keys plus truth. Use only inner out-of-fold rows for calibration.")
    inner = st.file_uploader("Inner OOF components and truth (.npz)", type="npz", key="inner")
    if inner and st.button("Calibrate"):
        try:
            heads, axes, truth = load_npz(inner, True)
            result = calibrate_inner(truth, heads, *axes)
            st.json(result)
            st.download_button("Download calibration", json.dumps(result, indent=2), "calibration.json")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            st.error(str(exc))
    st.subheader("Score a fixed outer forecast")
    outer = st.file_uploader("Outer components and truth (.npz)", type="npz", key="outer")
    frozen = st.file_uploader("Frozen calibration (.json)", type="json", key="scorecal")
    if outer and frozen and st.button("Score outer data"):
        try:
            heads, axes, truth = load_npz(outer, True)
            calibration = json.loads(frozen.getvalue())
            result, _ = score_outer(truth, heads, *axes, calibration)
            forecast = apply_calibration(heads, *axes, calibration)["candidate"]
            result["response_diagnostics"] = response_diagnostics(truth, forecast, *axes)
            st.json(result)
            st.download_button("Download scores", json.dumps(result, indent=2), "scores.json")
        except (ValueError, KeyError, TypeError, OSError) as exc:
            st.error(str(exc))

st.caption("Research use only. Component construction and split integrity must be established upstream. "
           "Cloud deployments process uploads on the server. Avoid identifiable or restricted data.")
