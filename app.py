"""Streamlit demo for the CirCor heart sound study."""
import base64
import json
from io import BytesIO
from hashlib import sha256
from math import gcd

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from PIL import Image
from scipy.signal import resample_poly, spectrogram

from inference import CLASSES, ROOT, SITES, audio_features, patient_features, probabilities

RESULTS = ROOT / "results"
LOCATIONS = {"AV": "Aortic", "MV": "Mitral", "PV": "Pulmonary", "TV": "Tricuspid"}
HOSTED_EXAMPLES = ROOT / "examples.json"


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def wave_preview(audio, rate):
    """Keep at most three seconds for the display. Features use the original input."""
    length = min(len(audio), 3 * rate)
    start = (len(audio) - length) // 2
    segment = audio[start:start + length]
    stride = max(1, len(segment) // 750)
    return segment[::stride], length / rate, segment, rate


@st.cache_data(show_spinner=False)
def read_example_recordings(patient):
    records = []
    for path in sorted((ROOT / "data" / "training_data").glob(f"{patient}_*.wav")):
        site = path.stem.split("_")[1]
        if site in SITES:
            audio, rate = sf.read(path)
            records.append({
                "site": site,
                "feature": audio_features(audio, rate),
                "preview": wave_preview(audio=audio, rate=rate),
                "duration": len(audio) / rate,
            })
    return records


def load_example():
    if HOSTED_EXAMPLES.exists():
        examples = json.loads(HOSTED_EXAMPLES.read_text())
        name = st.selectbox("Held-out example", list(examples))
        example = examples[name]
        row = [float("nan") if value is None else value for value in example["features"]]
        st.caption("This example contains extracted audio features.")
        return np.array(row), example["label"], []

    splits = pd.read_csv(RESULTS / "splits.csv")
    held_out = splits[splits.split == "test"].set_index("patient_id")
    ids = held_out.index.tolist()
    patient = st.selectbox("Held-out example", ids, format_func=lambda pid: f"Exam {ids.index(pid) + 1:03d}")
    records = read_example_recordings(patient)
    if records:
        return patient_features(records, SITES), held_out.loc[patient, "label"], records
    st.error("This example’s WAV files are missing. Run download.py to restore the dataset.")
    return None, None, []


def load_uploads():
    records = []
    errors = False
    st.caption("Add mono WAV files from one examination. One location is enough to run the model.")
    for site in SITES:
        upload = st.file_uploader(f"{LOCATIONS[site]} ({site})", type=["wav"], key=site)
        if upload is None:
            continue
        try:
            with sf.SoundFile(upload) as recording:
                rate = recording.samplerate
                if recording.channels != 1 or rate < 4000 or len(recording) < rate:
                    raise ValueError("Use mono audio of at least one second at 4,000 Hz or higher.")
                audio = recording.read()
            if rate != 4000:
                factor = gcd(rate, 4000)
                audio = resample_poly(audio, 4000 // factor, rate // factor)
            records.append({
                "site": site,
                "feature": audio_features(audio, 4000),
                "preview": wave_preview(audio, 4000),
                "duration": len(audio) / 4000,
            })
        except (ValueError, RuntimeError, OSError) as error:
            errors = True
            st.error(f"{site}: {error}")
    features = patient_features(records, SITES) if records and not errors else None
    return features, None, records


def show_chest_map(active, selected):
    # Reader faces the patient. The marks represent listening areas on the chest.
    ribs = "".join(
        f'<path d="M142 {y} C119 {y-12} 96 {y-12} 71 {y+4} M158 {y} Q194 {y-21} 229 {y+4}"/>'
        for y in range(72, 180, 18)
    )
    positions = {"AV": (134, 85, 42, 76), "PV": (166, 85, 257, 74),
                 "TV": (163, 136, 41, 151), "MV": (201, 148, 257, 169)}
    marks = []
    for code, (x, y, tx, ty) in positions.items():
        state = "selected" if code == selected else "available" if code in active else "missing"
        marks.append(
            f'<g class="{state}"><path class="leader" d="M{x} {y} L{tx} {ty}"/>'
            f'<circle cx="{x}" cy="{y}" r="5"/><text x="{tx}" y="{ty-5}" '
            f'text-anchor="middle">{code}</text></g>'
        )
    body = ('M130 13 Q131 33 114 37 L77 45 Q48 49 43 82 L34 139 '
            'M170 13 Q169 33 186 37 L223 45 Q252 49 257 82 L266 139 '
            'M70 80 Q62 113 74 153 L83 193 M230 80 Q238 113 226 153 L217 193 '
            'M82 51 Q110 43 147 60 Q150 64 153 60 Q190 43 218 51 M150 65 V159')
    st.markdown(
        '<div class="atlas"><div class="plate-title">Chest locations</div>'
        '<svg viewBox="0 0 300 205" aria-label="Schematic of four listening areas, facing the patient" role="img">'
        f'<g class="ribs">{ribs}</g><path class="torso" d="{body}"/>'
        + "".join(marks) + '</svg><div class="plate-foot">Anterior view'
        f'<span>{len(active)} / 4 sites supplied</span></div></div>', unsafe_allow_html=True,
    )
    st.caption(" · ".join(f"{site} {LOCATIONS[site]}" for site in positions))


def frequency_print(playback, rate):
    """Render relative power in the lowest 1 kHz of the displayed excerpt."""
    freq, _, power = spectrogram(playback, fs=rate, nperseg=256, noverlap=224)
    db = 10 * np.log10(np.maximum(power[freq <= 1000], 1e-16))
    ceiling = max(db.max(), -100)
    intensity = np.clip((db - ceiling + 55) / 55, 0, 1)[::-1]
    palette = np.array([[17, 31, 35], [32, 64, 68], [58, 113, 111],
                        [161, 189, 151], [255, 208, 122], [255, 244, 215]])
    channels = [np.interp(intensity, np.linspace(0, 1, len(palette)), channel)
                for channel in palette.T]
    output = BytesIO()
    Image.fromarray(np.stack(channels, axis=-1).astype(np.uint8)).save(output, format="PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def show_trace(by_site, site):
    record = by_site[site][0]
    samples, seconds, playback, rate = record["preview"]
    peak = max(float(np.max(np.abs(samples))), 1e-9)
    points = " ".join(
        f"{x:.1f},{y:.1f}"
        for x, y in zip(np.linspace(0, 800, len(samples)), 76 - 67 * samples / peak)
    )
    guides = "".join(
        f'<path d="M{x} 0V152" />' for x in range(0, 801, 80)
    ) + "".join(f'<path d="M0 {y}H800" />' for y in (26, 51, 76, 101, 126))
    spectrum = frequency_print(playback, rate)
    st.markdown(
        f'<div class="signal-panel">'
        f'<div class="signal-legend"><strong>{LOCATIONS[site]} recording</strong><span>{site} / {rate:,} Hz</span></div>'
        '<div class="trace-name">Amplitude</div>'
        f'<svg preserveAspectRatio="none" viewBox="0 0 800 152" role="img" aria-label="{seconds:.1f}-second heart sound waveform">'
        f'<g stroke="#34484a" stroke-width="1">{guides}</g>'
        f'<polyline points="{points}" fill="none" stroke="#e3cd90" stroke-width="1.5" '
        f'vector-effect="non-scaling-stroke" /></svg>'
        '<div class="trace-name">Frequency <span>0–1,000 Hz · brighter indicates stronger sound</span></div>'
        f'<img class="frequency-print" src="data:image/png;base64,{spectrum}" alt="Frequency content of the same excerpt, with higher frequencies at the top">'
        f'<div class="signal-labels"><span>0 s</span><span>{seconds / 2:.1f} s</span><span>{seconds:.1f} s</span></div></div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Center excerpt of a {record['duration']:.1f} s recording. The model uses the full supplied audio.")
    st.audio(playback, sample_rate=rate)


def show_prediction(features, reference, model_path):
    st.subheader("Murmur classification")
    fingerprint = None if features is None else sha256(features.tobytes()).hexdigest() + str(model_path)
    if st.button("Analyze recordings", disabled=features is None, type="primary", use_container_width=True):
        bundle = load_model(model_path)
        scores = probabilities(bundle["model"], features[None, :])[0]
        st.session_state.prediction = (fingerprint, scores)
    previous = st.session_state.get("prediction")
    if not previous or previous[0] != fingerprint:
        st.markdown('<p class="result-empty">Run the model to see the predicted label and all three scores.</p>', unsafe_allow_html=True)
        return
    scores = previous[1]
    label = CLASSES[int(scores.argmax())]
    st.subheader(f"Model output: {label}")
    if reference is not None:
        st.write(f"Dataset reference annotation: **{reference}**")
        if label == reference:
            st.success("Prediction matches the dataset annotation.")
        elif reference == "Present":
            st.warning("The model missed a murmur in this example.")
        else:
            st.warning("Prediction differs from the dataset annotation.")
    for name, value in zip(CLASSES, scores):
        st.progress(float(np.clip(value, 0, 1)), text=f"{name} · {value:.1%}")
    st.caption("Unknown is a dataset class. Scores are uncalibrated.")


def show_experiments():
    experiments = pd.read_csv(RESULTS / "experiments.csv")
    st.subheader("Recording length × listening sites")
    st.write("Four recording lengths and 15 sets of chest locations, evaluated on the same 108 test records.")
    sites = st.selectbox("Chest locations", experiments.sites.unique().tolist(),
                         index=experiments.sites.nunique() - 1)
    table = experiments.loc[experiments.sites == sites, [
        "duration", "macro_f1", "present_sensitivity", "present_auc", "weighted_accuracy"
    ]].rename(columns={
        "duration": "Duration", "macro_f1": "Macro F1", "present_sensitivity": "Murmur sensitivity",
        "present_auc": "ROC AUC", "weighted_accuracy": "Weighted accuracy"
    })
    st.dataframe(table, hide_index=True, column_config={
        name: st.column_config.NumberColumn(format="%.3f") for name in table.columns[1:]
    })
    st.caption("Saved test results for the selected locations. Each bar shows the fraction of murmur cases detected.")
    bars = "".join(
        f'<div class="duration-row"><b>{duration}{" s" if duration != "full" else ""}</b><div><i style="width:{score:.3%}"></i></div>'
        f'<span>{score:.1%}</span></div>'
        for duration, score in zip(table["Duration"], table["Murmur sensitivity"])
    )
    st.markdown(f'<section class="comparison"><h4>Murmur sensitivity · {sites}</h4>{bars}</section>',
                unsafe_allow_html=True)
    st.image(str(RESULTS / "duration.png"))
    st.caption("The chart uses all four locations. The paired cohort included only three Unknown test cases.")


def show_robustness(study):
    path = RESULTS / "robustness.json"
    if not path.exists():
        return
    rows = pd.read_json(path)
    selected = rows.loc[rows.study == study, [
        "condition", "n", "unknown_n", "macro_f1", "present_sensitivity", "present_specificity"
    ]].rename(columns={
        "condition": "Condition", "n": "Records", "unknown_n": "Unknown",
        "macro_f1": "Macro F1", "present_sensitivity": "Murmur sensitivity",
        "present_specificity": "Specificity",
    })
    st.dataframe(selected, hide_index=True, column_config={
        "Macro F1": st.column_config.NumberColumn(format="%.3f"),
        "Murmur sensitivity": st.column_config.NumberColumn(format="percent"),
        "Specificity": st.column_config.NumberColumn(format="percent"),
    })


def main():
    st.set_page_config(page_title="Heart Murmur Study", layout="wide")
    css = (ROOT / "interface.css").read_text()
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.markdown(
        '<header class="study-header"><h1>Auscultation Atlas</h1>'
        '<span>CirCor DigiScope</span></header>',
        unsafe_allow_html=True,
    )
    model_path = RESULTS / "followup_model.joblib"
    if not model_path.exists():
        model_path = RESULTS / "full_cohort_model.joblib"
    if not model_path.exists():
        st.info("Run full_cohort.py after the experiment pipeline to train the demo model.")
        st.stop()

    demo, experiments = st.tabs(["Try the model", "Duration and locations"])
    with demo:
        rail, workspace = st.columns([1, 2.55], gap="large")
        with rail:
            st.subheader("Examination")
            use_example = HOSTED_EXAMPLES.exists() or st.checkbox("Try a held-out dataset example", value=True)
            features, reference, records = load_example() if use_example else load_uploads()
            by_site = {site: [r for r in records if r["site"] == site] for site in SITES}
            active = [site for i, site in enumerate(SITES)
                      if by_site[site] or (features is not None and features[i * 73] == 1)]
            map_slot = st.container()
        with workspace:
            st.markdown('<h2 class="workspace-title">Listening room</h2>', unsafe_allow_html=True)
            site = None
            if records:
                site = st.radio("Listen to a location", [x for x in SITES if by_site[x]], horizontal=True)
                show_trace(by_site, site)
            else:
                message = ("This example contains extracted features. Playback requires the original recording."
                           if active else "Add a WAV recording to see and hear its signal.")
                st.markdown(f'<div class="signal-panel waiting"><strong>Recording trace</strong><p>{message}</p></div>',
                            unsafe_allow_html=True)
            with st.container(key="classification"):
                show_prediction(features, reference, model_path)
        with map_slot:
            show_chest_map(active, site)
    with experiments:
        show_experiments()
        if (RESULTS / "robustness.json").exists():
            st.subheader("Broader duration check")
            st.caption("Five patient-grouped folds. Each duration uses the same set of recordings and includes incomplete-site exams.")
            show_robustness("Matched recordings")
    st.markdown("Research demonstration for education only · Data source: [CirCor DigiScope v1.0.3](https://doi.org/10.13026/tshs-mw03).")


if __name__ == "__main__":
    main()
