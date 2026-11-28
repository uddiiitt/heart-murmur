"""Create a small Streamlit Community Cloud bundle from an explicit file list."""
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import joblib
import numpy as np
import pandas as pd

from inference import CLASSES, ROOT, SITES, patient_features


def main():
    results = ROOT / "results"
    splits = pd.read_csv(results / "splits.csv")
    cache = joblib.load(ROOT / "data" / "features.joblib")
    test = splits[splits.split == "test"]
    examples = {}
    for index, label in enumerate(CLASSES, start=1):
        patient = test.loc[test.label == label, "patient_id"].iloc[0]
        row = patient_features(cache[str(patient)]["None"], SITES)
        examples[f"Example {index}"] = {
            "label": label,
            "features": [float(x) if np.isfinite(x) else None for x in row],
        }

    files = [
        "app.py", "interface.css", ".streamlit/config.toml", "inference.py", "requirements.txt", "ATTRIBUTION.md",
        "data/LICENSE.txt", "results/followup_model.joblib",
        "results/model_followup.json", "results/full_cohort_metrics.json",
        "results/experiments.csv", "results/duration.png",
        "results/full_cohort_confusion.png", "results/robustness.json",
    ]
    destination = ROOT.parent / "heart-murmur-streamlit.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(ROOT / file, file)
        archive.write(ROOT / "DEPLOY.md", "README.md")
        archive.writestr("examples.json", json.dumps(examples, allow_nan=False))
    print(destination)


if __name__ == "__main__":
    main()
