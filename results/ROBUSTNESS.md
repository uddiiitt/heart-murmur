# Follow-up checks on model and recording duration

The first results came from one internal test split. The duration and location comparison also required all four standard sites and long recordings, leaving only three Unknown records in its test set. These follow-up checks use five patient-grouped folds. Each record gets a prediction from a model trained without that record or any linked repeat examination. The data still come from CirCor, and both model setups were informed by earlier work on CirCor.

## Does the model improvement hold across folds?

| Model | Murmurs detected | Sensitivity | Specificity | Macro F1 |
|---|---:|---:|---:|---:|
| Random forest | 68/179 | 38.0% | 95.4% | 0.551 |
| Logistic regression | 97/179 | 54.2% | 77.3% | 0.487 |

The logistic regression model catches more murmurs but also flags more records with an Absent or Unknown reference label. The random forest has higher average F1 across the three classes. The earlier claim of a macro F1 gain describes one split. The five-fold check does not reproduce that gain.

## Does shorter audio make a difference in a broader cohort?

The follow-up keeps the same recordings and patients across the four durations. Each patient needs at least one standard-site recording of at least 10 seconds. Recordings shorter than 10 seconds are outside this comparison. The data cover 939 records, including 68 Unknown and 178 Present. Each duration uses a separately trained logistic regression model with the same settings and folds.

| Recording duration | Macro F1 | Murmurs detected | Sensitivity |
|---|---:|---:|---:|
| Full | 0.490 | 96/178 | 53.9% |
| 10 seconds | 0.469 | 95/178 | 53.4% |
| 5 seconds | 0.474 | 91/178 | 51.1% |
| 3 seconds | 0.457 | 88/178 | 49.4% |

Five seconds matched the full-length macro F1 in the original small comparison. In this broader check it scored lower. These point estimates do not establish an acceptable minimum length. The original location comparisons still apply to the smaller complete-site cohort and may not generalize to examinations with missing locations.

## What remains

A future model comparison should use an independent cohort or a locked test set for the final evaluation. A model that preserves the sequence of heart sounds could be compared with the current summary features. Agree on useful sensitivity and specificity targets before assessing a candidate on independent data. The present prototype is suitable for demonstrating the research workflow.

Run `.venv/bin/python robustness.py` after the original experiment pipeline. It saves machine-readable metrics in `robustness.json` and matching fold-level predictions in the local `audit_*.csv` files.
