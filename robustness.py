"""Audit the earlier findings using five patient-grouped folds and a broader cohort."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline import CLASSES, ROOT, SITES, patient_features, probabilities, score


def logistic_model():
    # Freeze the specification from the previous validation comparison.
    return make_pipeline(
        SimpleImputer(keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
    )


def forest_model():
    return make_pipeline(
        SimpleImputer(keep_empty_features=True),
        RandomForestClassifier(
            n_estimators=200, max_leaf_nodes=45, class_weight="balanced",
            random_state=6789, n_jobs=2,
        ),
    )


def evaluate(factory, matrix, labels, groups, fold_ids, eligible):
    predictions = np.full((len(labels), len(CLASSES)), np.nan)
    for fold in np.unique(fold_ids):
        train = eligible & (fold_ids != fold)
        test = eligible & (fold_ids == fold)
        assert not set(groups[train]).intersection(groups[test])
        model = factory().fit(matrix[train], labels[train])
        predictions[test] = probabilities(model, matrix[test])
    assert np.isfinite(predictions[eligible]).all()
    assert np.isnan(predictions[~eligible]).all()
    metrics = score(labels[eligible], predictions[eligible])
    for index, label in enumerate(CLASSES):
        metrics[label.lower() + "_n"] = int((labels[eligible] == label).sum())
    metrics["present_average_precision"] = float(
        average_precision_score(labels[eligible] == "Present", predictions[eligible, 0])
    )
    return metrics, predictions


def main():
    results = ROOT / "results"
    meta = pd.read_csv(results / "splits.csv")
    cache = joblib.load(ROOT / "data" / "features.joblib")
    records = [cache[str(patient)] for patient in meta.patient_id]
    labels = meta.label.to_numpy()
    groups = meta.group.to_numpy()
    fold_ids = np.full(len(meta), -1)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=2029)
    for fold, (_, test) in enumerate(folds.split(meta, labels, groups)):
        assert (fold_ids[test] < 0).all()
        fold_ids[test] = fold
    assert (fold_ids >= 0).all()
    assert pd.DataFrame({"group": groups, "fold": fold_ids}).groupby("group").fold.nunique().max() == 1

    all_rows = np.ones(len(meta), dtype=bool)
    full = np.array([patient_features(patient["None"], SITES) for patient in records])

    # Compare the same recordings at each duration. Every retained recording is
    # at least 10 seconds. At least one standard chest location is sufficient.
    matched_full = [
        [item for item in patient["None"] if item["site"] in SITES and item["seconds"] >= 10]
        for patient in records
    ]
    eligible = np.array([bool(items) for items in matched_full])
    runs = [
        ("Full cohort", "Random forest", forest_model, full, all_rows),
        ("Full cohort", "Logistic regression", logistic_model, full, all_rows),
    ]
    for duration in (None, 10, 5, 3):
        if duration is None:
            matched = matched_full
        else:
            matched = []
            for patient, original in zip(records, matched_full):
                # The cache lists each duration in the original WAV order, omitting
                # WAVs shorter than that duration. Recover the same recording indices.
                retained = [item for item in patient["None"] if item["seconds"] >= duration]
                cropped = patient[str(duration)]
                assert [item["site"] for item in retained] == [item["site"] for item in cropped]
                matched_crops = [
                    crop for raw, crop in zip(retained, cropped)
                    if raw["site"] in SITES and raw["seconds"] >= 10
                ]
                assert len(original) == len(matched_crops)
                matched.append(matched_crops)
        matrix = np.array([patient_features(items, SITES) for items in matched])
        runs.append(("Matched recordings", f"{duration or 'Full'}", logistic_model, matrix, eligible))

    rows = []
    for study, condition, factory, matrix, included in runs:
        metrics, predictions = evaluate(factory, matrix, labels, groups, fold_ids, included)
        rows.append({"study": study, "condition": condition, **metrics})
        name = condition.lower().replace(" ", "_")
        frame = meta.loc[included, ["patient_id", "group", "label"]].copy()
        frame["fold"] = fold_ids[included]
        for index, label in enumerate(CLASSES):
            frame[label] = predictions[included, index]
        frame.to_csv(results / f"audit_{name}.csv", index=False)
        print(study, condition, metrics["n"], round(metrics["macro_f1"], 3), flush=True)
    (results / "robustness.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
