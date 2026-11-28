# Real run results

CirCor v1.0.3. 942 patient records; 539 qualify for paired duration and complete-location comparisons.

Eligible patient counts:

| split      |   Absent |   Present |   Unknown |
|:-----------|---------:|----------:|----------:|
| test       |       79 |        26 |         3 |
| train      |      255 |        60 |         4 |
| validation |       88 |        20 |         4 |

Full duration / all four sites: test n=108, macro F1=0.377, Present sensitivity=0.154, specificity=1.000, Present ROC AUC=0.795, weighted accuracy=0.454.

Official unchanged baseline on paired test cohort: macro F1=0.308, Present sensitivity=0.038, weighted accuracy=0.385. Official baseline trains on all training patients and uses demographics, so this is contextual.

Configuration ranked first using validation macro F1 only: 10_PV. The ranked subset remains part of the original study.

Duration experiments (same patients, all four locations):

| duration   |   n |   macro_f1 |   present_sensitivity |   present_auc |   weighted_accuracy |
|:-----------|----:|-----------:|----------------------:|--------------:|--------------------:|
| full       | 108 |      0.377 |                 0.154 |         0.795 |               0.454 |
| 10         | 108 |      0.355 |                 0.115 |         0.794 |               0.431 |
| 5          | 108 |      0.377 |                 0.154 |         0.809 |               0.454 |
| 3          | 108 |      0.355 |                 0.115 |         0.778 |               0.431 |

Full/all-site 95% percentile bootstrap intervals (1000 patient-group draws):

- macro_f1: 0.304 to 0.443
- present_sensitivity: 0.037 to 0.286
- weighted_accuracy: 0.351 to 0.573

These are exploratory internal-test results, not clinical validation or official Challenge test results. A small Unknown class, a single split, complete-site eligibility and one crop position limit conclusions. Full per-condition metrics, predictions and paired-difference intervals are supplied. No noninferiority claim is justified by point estimates alone.

Validation: patient separation, paired IDs, valid probability arrays, reloaded model inference, Streamlit example selection and analysis button exercised by validate.py. Five unit checks include comparison to the official evaluator.

## Full cohort baseline and demo

Trained on all 563 training records; tested on all 190 held-out records. Macro F1=0.517; Present sensitivity=0.366; specificity=0.953; Present AUC=0.798. This separately saved model is the original full-cohort baseline.

The paired experiment cohort has only 4 Unknown training, 4 Unknown validation and 3 Unknown test records. Its three-class metrics cannot support strong conclusions about Unknown. Full-cohort evaluation has 20 Unknown test records. Neither model is clinically validated.

## Model follow-up for the demonstration

Logistic regression had the highest validation average precision for Present (0.538) and powers the demo.

| Model                  |   Macro F1 |   Present sensitivity |   Specificity |   Present AUC |
|:-----------------------|-----------:|----------------------:|--------------:|--------------:|
| Original random forest |      0.517 |                 0.366 |         0.953 |         0.798 |
| Logistic regression    |      0.557 |                 0.585 |         0.826 |         0.764 |

A binary threshold set on validation detected 36/41 murmurs at 40.3% specificity on test. It flagged 89 records labeled Absent or Unknown. The live demo uses the highest of the three class scores. This exploratory analysis reused the previously reported internal test split. The 60 duration and location results use the original forest.
