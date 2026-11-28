"""Select an audio classifier and exploratory murmur threshold on validation only."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pipeline import CLASSES, ROOT, SITES, patient_features, probabilities, score


def threshold_at_sensitivity(truth, scores, target=0.8):
    positive_scores = np.sort(scores[truth])[::-1]
    return float(positive_scores[int(np.ceil(target * len(positive_scores))) - 1])


def binary_metrics(truth, scores, threshold):
    predicted = scores >= threshold
    return {
        "detected": int(predicted[truth].sum()),
        "present": int(truth.sum()),
        "sensitivity": float(predicted[truth].mean()),
        "specificity": float((~predicted[~truth]).mean()),
        "false_positives": int(predicted[~truth].sum()),
    }


def main():
    results = ROOT / "results"
    splits = pd.read_csv(results / "splits.csv")
    features = joblib.load(ROOT / "data/features.joblib")
    matrix = np.array([
        patient_features(features[str(pid)]["None"], SITES)
        for pid in splits.patient_id
    ])
    train = splits.split == "train"
    validation = splits.split == "validation"
    test = splits.split == "test"
    labels = splits.label.to_numpy()
    candidates = {
        "Random forest (original)": make_pipeline(
            SimpleImputer(keep_empty_features=True),
            RandomForestClassifier(n_estimators=200, max_leaf_nodes=45,
                                   class_weight="balanced", random_state=6789, n_jobs=2),
        ),
        "Extra trees": make_pipeline(
            SimpleImputer(keep_empty_features=True),
            ExtraTreesClassifier(n_estimators=300, max_leaf_nodes=64,
                                 class_weight="balanced", random_state=6789, n_jobs=2),
        ),
        "Logistic regression": make_pipeline(
            SimpleImputer(keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000),
        ),
    }
    validation_truth = labels[validation] == "Present"
    validation_ap = {}
    for name, model in candidates.items():
        model.fit(matrix[train], labels[train])
        validation_scores = probabilities(model, matrix[validation])[:, 0]
        validation_ap[name] = float(average_precision_score(validation_truth, validation_scores))

    winner = max(validation_ap, key=validation_ap.get)
    model = candidates[winner]
    va = probabilities(model, matrix[validation])[:, 0]
    threshold = threshold_at_sensitivity(validation_truth, va)
    test_p = probabilities(model, matrix[test])
    test_truth = labels[test] == "Present"
    report = {
        "model": winner,
        "validation_average_precision": validation_ap,
        "validation_sensitivity_target": 0.8,
        "threshold": threshold,
        "validation_threshold": binary_metrics(validation_truth, va, threshold),
        "test_threshold": binary_metrics(test_truth, test_p[:, 0], threshold),
        "test_three_class": score(labels[test], test_p),
        "test_average_precision": float(average_precision_score(test_truth, test_p[:, 0])),
    }
    (results / "model_followup.json").write_text(json.dumps(report, indent=2) + "\n")
    joblib.dump({"model": model, "sites": SITES, "classes": CLASSES},
                results / "followup_model.joblib", compress=3)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
