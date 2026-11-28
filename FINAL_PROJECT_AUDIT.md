# Final Project Audit

Verified against the local project files and models. Audit scope: university research prototype using recorded heart sounds. No claims of medical readiness or official leaderboard performance.

## 1. What the project does

1. Downloads and verifies the public CirCor DigiScope v1.0.3 release. Builds reproducible patient-grouped train, validation, and test partitions and a cache of extracted features.
2. Runs the preserved official PhysioNet Python example as a reference. Trains a separate audio-only random forest and 60 versions for different recording lengths and chest-site combinations. Saves test predictions, metrics, plots, and patient-group bootstrap comparisons.
3. Compares three audio classifiers on validation data, saves a logistic regression pipeline for the demo, and reports a separate experimental sensitivity threshold. Runs a five-fold grouped comparison and a broader analysis of shorter recordings using matching WAV files.
4. Runs a local Streamlit app with a held-out example picker, a mono WAV upload input for each standard site, and model output with three scores. The **Duration and locations** tab filters saved experiment results. **Model evaluation** displays metrics from the initial and five-fold studies. The app does not retrain a model when opened or when a user changes the experiment filter.
5. Packages an example-only version for Streamlit Community Cloud. It includes three pre-extracted CirCor feature vectors, the fitted model, and aggregate results. The package calculates predictions from those features when clicked. It has no WAV upload option, dataset audio, or patient-ID table. A public deployment was not verified.

## 2. Data, model, and patient separation

- **Dataset:** [CirCor DigiScope v1.0.3](https://doi.org/10.13026/tshs-mw03), the public release used for the PhysioNet 2022 Challenge. There are **942 examination records, 872 linked groups, and 3,163 WAV files**. The reference labels are Present (179), Unknown (68), and Absent (695). The audit checked 4,108 hashes, including 942 patient text files and three metadata/license files.
- **Audio features:** mean-centered, RMS-normalized mono audio. A 64 ms spectrogram window moves by 32 ms. The code summarizes 24 log-spaced bands from 20 to 1,800 Hz using the mean, standard deviation, and 90th-minus-10th percentile log power. It averages repeats within each site. Four site blocks of 72 features plus an availability flag give 292 columns. AV = aortic, MV = mitral, PV = pulmonary, TV = tricuspid. PhC is omitted from the audio models. IDs, diagnoses, demographics, and annotated murmur locations do not enter the audio model's inputs.
- **Official comparator:** unchanged PhysioNet `team_code.py` and `helper_code.py`. Random forest with 123 trees, at most 45 leaves, and seed 6789. It uses demographics and waveform summaries. The official example also fits an outcome classifier, which this project does not evaluate or expose.
- **Audio forest:** training-only mean imputation, 200 trees, at most 45 leaves, balanced class weights, seed 6789. Each ablation fits a new model for its input configuration. The full-cohort forest is a separate fit.
- **Demo model:** mean imputation, standardization, and scikit-learn three-class logistic regression with C=0.1, balanced class weights, and max_iter=2000. It won the initial validation comparison by Present-vs-rest average precision (0.537813807 vs 0.464846349 for the forest and 0.464221093 for extra trees). It returns the label with the highest score. The app also has a fallback to the saved full-cohort forest when the follow-up model file is missing. Neither model is a neural network.
- **Leakage checks:** `pipeline.py:grouped_splits` merges linked Additional IDs transitively. The saved split exactly matched an independent rerun using outer/inner seeds 2026 and 2027. There were no shared groups or byte-identical WAV hashes across train, validation, and test. This cannot rule out undisclosed aliases or re-encoded near-duplicates. Imputation, scaling where applicable, and fitting happen on the training side. Per-record feature computation does not learn from other records. The five-fold rerun used grouped stratification (seed 2029) with no cross-fold group overlap and one out-of-fold prediction per included record.

| Cohort | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Full initial split | 563 | 189 | 190 | 942 |
| Strict paired duration/site subset | 319 | 112 | 108 | 539 |

The strict test set has 79 Absent, 26 Present, and 3 Unknown records. The full initial test set has 129 Absent, 41 Present, and 20 Unknown. These are record counts, not unique people.

## 3. Verified model performance

Accuracy is three-class exact-label accuracy. F1 is the mean across Present, Unknown, and Absent. Sensitivity is Present recall. Specificity is the share of Absent or Unknown records not predicted Present. AUROC uses the continuous Present score versus both other labels. All metrics below are proportions, shown to nine decimals. Source files preserve additional precision.

| Model / condition | n | Accuracy | Sensitivity | Specificity | Macro F1 | Present AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Demo logistic regression, initial test | 190 | 0.636842105 | 0.585365854 | 0.825503356 | 0.557126809 | 0.764118514 |
| Full-cohort audio forest, same initial test | 190 | 0.736842105 | 0.365853659 | 0.953020134 | 0.517268972 | 0.797839254 |
| Official example, strict paired test | 108 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.627110694 |
| Audio forest full four-site baseline, strict paired test | 108 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.794559099 |
| Random forest (grouped five-fold) | 942 | 0.761146497 | 0.379888268 | 0.954128440 | 0.551020794 | 0.761980421 |
| Logistic regression (grouped five-fold) | 942 | 0.601910828 | 0.541899441 | 0.773263434 | 0.486879996 | 0.732729523 |

The demo model detected 24/41 Present records on its initial test. The full-cohort forest detected 15/41. The comparison used a previously reported test split. Across five grouped folds, logistic regression detected 97/179 and flagged 173/763 Absent or Unknown records, while the forest detected 68/179 and flagged 35/763. The initial macro F1 gain from logistic regression reversed in the five-fold check.

The exploratory Present-score cutoff (0.114418544290) was chosen on validation to target at least 80% sensitivity. On the 190-record internal test, it detected 36/41 (87.804878%) and flagged 89/149 Absent or Unknown records, for 40.268456% specificity. This binary cutoff is not the app's prediction rule. These scores were not calibrated as clinical probabilities.

The official example trains on all 563 training records and uses demographics. The paired audio forest trains on 319 records with complete eligible inputs. Those models share the 108-record test subset. The comparison cannot isolate the effect of the model architecture.

## 4. Duration results

**Strict four-site comparison.** Each of 60 forests was trained separately. All four durations and 15 subsets use the same 319 training, 112 validation, and 108 test records. Eligibility requires all four standard sites and all of an exam’s cached WAV files to support 10-second clips. Clips are deterministic center crops with no padding or start-position sampling. Full uses the untrimmed recordings for the selected sites.

| Duration | n | Accuracy | Sensitivity | Specificity | Macro F1 | Present AUROC |
|---|---:|---:|---:|---:|---:|---:|
| full / AV+MV+PV+TV | 108 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.794559099 |
| 10 / AV+MV+PV+TV | 108 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.794324578 |
| 5 / AV+MV+PV+TV | 108 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.809099437 |
| 3 / AV+MV+PV+TV | 108 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.777908068 |

**Broader matched-duration comparison.** Same 939 records and same qualifying WAVs at every duration. Requires at least one standard-site WAV of at least 10 seconds, with 178 Present, 68 Unknown, and 693 Absent. Each duration uses its own fitted logistic regression within each of the same five folds. These are pooled out-of-fold results.

| Duration | n | Accuracy | Sensitivity | Specificity | Macro F1 | Present AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Full | 939 | 0.604898829 | 0.539325843 | 0.777923784 | 0.490034503 | 0.732728964 |
| 10 | 939 | 0.586794462 | 0.533707865 | 0.771353482 | 0.468999321 | 0.728897518 |
| 5 | 939 | 0.588924388 | 0.511235955 | 0.754270696 | 0.474004289 | 0.701472043 |
| 3 | 939 | 0.577209798 | 0.494382022 | 0.771353482 | 0.457034459 | 0.710456378 |

Full, 10, 5, and 3 seconds detected 96, 95, 91, and 88 of 178 Present records, respectively. In the strict four-site comparison, 5 seconds matched full audio at 0.376684882 (rounded to 0.377) macro F1 and 4/26 sensitivity. The paired bootstrap interval for the F1 difference was approximately −0.06069 to +0.05799. There is insufficient evidence for equivalence or a minimum recording time. Bootstrap intervals resample linked groups 1,000 times on the fixed test predictions, with no retraining or multiplicity adjustment.


## 5. Chest locations and best combinations

The table chooses the highest validation macro F1 **within each site count**, across all four durations. Its test scores show what happened after each validation choice. There were 16 one-site configurations, 24 two-site configurations, 16 three-site configurations, and 4 four-site configurations. Full 60-condition results follow in the appendix.

| Site count and validation choice | n | Accuracy | Sensitivity | Specificity | Macro F1 | Present AUROC |
|---|---:|---:|---:|---:|---:|---:|
| 1 site: 10_PV (validation F1 0.427174200) | 108 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.767589118 |
| 2 sites: full_MV+PV (validation F1 0.410430839) | 108 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.788696060 |
| 3 sites: full_AV+MV+PV (validation F1 0.384756860) | 108 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.784709193 |
| 4 sites: 10_AV+MV+PV+TV (validation F1 0.384756860) | 108 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.794324578 |

2-site validation ties: `full_MV+PV`, `10_AV+PV`. The table shows the first in the saved configuration order.

- 1 site: observed test macro F1 range 0.281639929 to 0.434006734 across durations and combinations.
- 2 sites: observed test macro F1 range 0.281639929 to 0.451089933 across durations and combinations.
- 3 sites: observed test macro F1 range 0.307845480 to 0.434006734 across durations and combinations.
- 4 sites: observed test macro F1 range 0.355197401 to 0.376684882 across durations and combinations.

- **Validation winner:** `10_PV` (10 seconds at PV), using validation macro F1. Its test macro F1 was 0.355197401 (rounded to 0.355) and sensitivity was 3/26.
- **Highest observed test macro F1, accuracy, sensitivity, and challenge weighted accuracy:** `full_PV+TV`, with macro F1 0.451089933, accuracy 87/108, and sensitivity 8/26. This is a descriptive maximum across 60 runs. It was not selected on validation and should not be presented as a confirmed optimum.
- **Highest observed test AUROC:** `5_AV+PV+TV` (0.860225141). This ranking metric uses the Present score rather than the three-class label. All 60 paired models had 100% specificity under the highest-score decision rule, with low Present sensitivity.


## 6. Recording effort

Baseline for this calculation is **full-length at AV+MV+PV+TV** on the same 108 strict test examinations. Timings are aggregate audio used in the evaluation, verified against the duration of the original WAVs, with fixed crops calculated per included file. Some sites have repeat files. The percent reductions measure audio input and site count, not appointment time, stethoscope handling time, or a prospective screening workflow.

| Configuration | Sites | WAV inputs | Total seconds | Seconds per exam, mean | Audio reduction | Site reduction |
|---|---:|---:|---:|---:|---:|---:|
| full_AV+MV+PV+TV | 4 | 435 | 10105.056 | 93.565 | 0.00% | 0% |
| 10_PV | 1 | 109 | 1090.000 | 10.093 | 89.21% | 75% |
| full_PV+TV | 2 | 217 | 5056.784 | 46.822 | 49.96% | 50% |
| 10_AV+MV+PV+TV | 4 | 435 | 4350.000 | 40.278 | 56.95% | 0% |
| 5_AV+MV+PV+TV | 4 | 435 | 2175.000 | 20.139 | 78.48% | 0% |
| 3_AV+MV+PV+TV | 4 | 435 | 1305.000 | 12.083 | 87.09% | 0% |

The validation winner reduces the site count by **75%** and audio input by **89.21%**, compared with full audio at four sites. Its test macro F1 and sensitivity were lower than the full four-site baseline (0.355 vs 0.377 and 3/26 vs 4/26). The descriptive test winner used full audio at two sites, so its reduction comes from omitting locations rather than truncating recordings.

## 7. Original work and reused code

- [Official Python classifier](https://github.com/physionetchallenges/python-classifier-2022) at `3480b7c40cee38d5a0a894404d530a59b44952d2` and [official evaluator](https://github.com/physionetchallenges/evaluation-2022) at `e5540fbb50dde3bae243a433aeb1483471c0b29c` are preserved references.
- [Walker et al. DBRes repository](https://github.com/Benjamin-Walker/heart-murmur-detection) at `75bee95c4dc1975bf9652a9331172ca0d79054b5` and [SpectroHeart](https://github.com/ikwak2/SpectroHeart) at `bd6df82da3e3d51300c6b70e990642842bf937f7` were inspected. The executed pipeline does not import either repository or use their trained weights. Their published numbers do not belong to this project.
- The contribution is the combination of the audio-only feature and training pipeline, grouping linked examinations, controlled duration/site experiments, paired uncertainty and broader follow-up, reproducible artifacts, and the live demo. The classifiers, public dataset, and challenge metric are established resources. See `ATTRIBUTION.md` for license and citation details.

## 8. Verification and limitations

**Verified during the audit:** Five unit tests and `validate.py` passed. Independently recomputed metrics including confusion matrices for all 60 saved ablation test prediction files, two saved reference/forest test prediction files, and six saved out-of-fold prediction files. Reloaded the demo model, matched all initial-test metrics on 190 records, and reproduced its score vectors by fitting a fresh pipeline. Fresh refits reproduced test scores and validation macro F1 for the strict baseline, validation winner, and descriptive test winner. Verified checksums, split reconstruction, fold membership, and cached durations on the strict test cohort. In the running local app, exercised held-out selection, a real one-site WAV upload, and both results tabs. Extracted the shipped ZIP into a separate folder and exercised all three hosted examples and the experiment filter with Python 3.12, without relying on the project dataset.

**Incomplete or outside verification:** No external or official hidden-test evaluation, prospective acquisition study, hardware/device generalization study, clinical calibration, or noise/crop-position stress test. The strict location study has only three Unknown test cases and no broader matched-location follow-up. Multiple condition comparisons are exploratory. No independent evaluation of the later model selection beyond CirCor, and no nested model selection in the five-fold check. The cached deterministic features have no automatic invalidation when source/extractor changes. No live side-by-side duration/site inference controls or small sequence model were implemented. Reduced configurations have saved scores, with only the paired full four-site fit saved as a model bundle; the results tab displays metrics instead of predicting with each reduced fit. One real WAV upload path was exercised; multi-file usability, device compatibility, invalid-format edge cases and resampling paths were not exhaustively tested. The machine-local Streamlit URL is not an instructor-shareable public URL.

## 9. Evidence paths

Paths below are relative to this audit file.

| Evidence | Paths |
|---|---|
| Download provenance | `data/SHA256SUMS.txt`, `data/download.log`, `data/training_data.csv`, `download.py` |
| Patient grouping and eligibility | `pipeline.py`, `results/splits.csv`, `results/eligibility.csv`, `results/audit_*.csv` |
| All 60 configurations | `results/experiments.csv`, `results/selection.json`, `results/{condition}_predictions.csv`, `results/run.log` |
| Reference and full-cohort scores | `results/official_metrics.json`, `results/official_predictions.csv`, `results/full_cohort_metrics.json`, `results/full_cohort_predictions.csv`, `results/model_followup.json` |
| Models | `results/official_model/model.sav`, `results/demo_model.joblib` (paired forest), `results/full_cohort_model.joblib`, `results/followup_model.joblib` (active logistic regression) |
| Follow-up, uncertainty, figures | `robustness.py`, `uncertainty.py`, `results/robustness.json`, `results/bootstrap_intervals.csv`, `results/duration.png`, `results/locations.png`, `results/roc.png`, `results/full_cohort_confusion.png` |
| Demo | `app.py`, `inference.py`, `DEPLOY.md`, `deploy_demo.py`, `../heart-murmur-streamlit.zip` |
| Tests and original logs | `tests/`, `validate.py`, `verify_metrics.py`, `results/tests.log`, `results/validation.log`, `results/metric_verification.log` |

## 10. Run or reproduce

From this project folder on the Mac, start the existing app:

```sh
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open [localhost:8501](http://127.0.0.1:8501/) and select a held-out example, or double-click `Launch Demo.command`. For a fresh environment and full reproduction, retain the vendored sources and run:

```sh
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python download.py
.venv/bin/python pipeline.py
.venv/bin/python full_cohort.py
.venv/bin/python improve_model.py
.venv/bin/python robustness.py
.venv/bin/python uncertainty.py
.venv/bin/python plot_results.py
.venv/bin/python verify_metrics.py
.venv/bin/python -m pytest tests -q
.venv/bin/python validate.py
.venv/bin/python deploy_demo.py
```

For a clean extraction after preprocessing changes, move aside the previous `data/features.joblib` before running `pipeline.py`; otherwise it reuses the existing cache. Retraining writes to `results/`. Load only trusted local model files. To host the example-only package, follow `DEPLOY.md`, using `app.py` and Python 3.12. Use the packaged archive rather than the full local data and results folder.

## Appendix: all 60 paired configurations

Each row shares the same 108-record test set. `full` means untrimmed WAV audio. `Val F1` is measured on the 112-record eligible validation set. All other columns are test values. The authoritative full-precision values and confusion matrices are in `results/experiments.csv`.

| Condition | Sites | Val F1 | Accuracy | Sensitivity | Specificity | Macro F1 | Present AUROC | Weighted accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_AV | 1 | 0.384756860 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.684333959 | 0.408256881 |
| full_MV | 1 | 0.356902357 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.709193246 | 0.408256881 |
| full_PV | 1 | 0.352387258 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.828564728 | 0.431192661 |
| full_TV | 1 | 0.356902357 | 0.796296296 | 0.269230769 | 1.000000000 | 0.434006734 | 0.814258912 | 0.522935780 |
| full_AV+MV | 2 | 0.352387258 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.738742964 | 0.431192661 |
| full_AV+PV | 2 | 0.384756860 | 0.787037037 | 0.230769231 | 1.000000000 | 0.415976059 | 0.784474672 | 0.500000000 |
| full_AV+TV | 2 | 0.326553402 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.769699812 | 0.454128440 |
| full_MV+PV | 2 | 0.410430839 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.788696060 | 0.454128440 |
| full_MV+TV | 2 | 0.323232323 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.808161351 | 0.454128440 |
| full_PV+TV | 2 | 0.348072562 | 0.805555556 | 0.307692308 | 1.000000000 | 0.451089933 | 0.831378987 | 0.545871560 |
| full_AV+MV+PV | 3 | 0.384756860 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.784709193 | 0.454128440 |
| full_AV+MV+TV | 3 | 0.323232323 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.819418386 | 0.454128440 |
| full_AV+PV+TV | 3 | 0.379251701 | 0.796296296 | 0.269230769 | 1.000000000 | 0.434006734 | 0.804174484 | 0.522935780 |
| full_MV+PV+TV | 3 | 0.352387258 | 0.777777778 | 0.192307692 | 1.000000000 | 0.396904171 | 0.818245779 | 0.477064220 |
| full_AV+MV+PV+TV | 4 | 0.352387258 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.794559099 | 0.454128440 |
| 10_AV | 1 | 0.326553402 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.690431520 | 0.385321101 |
| 10_MV | 1 | 0.293333333 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.671200750 | 0.408256881 |
| 10_PV | 1 | 0.427174200 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.767589118 | 0.431192661 |
| 10_TV | 1 | 0.323232323 | 0.777777778 | 0.192307692 | 1.000000000 | 0.396904171 | 0.763133208 | 0.477064220 |
| 10_AV+MV | 2 | 0.326553402 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.665572233 | 0.385321101 |
| 10_AV+PV | 2 | 0.410430839 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.805347092 | 0.408256881 |
| 10_AV+TV | 2 | 0.352387258 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.834193246 | 0.431192661 |
| 10_MV+PV | 2 | 0.326553402 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.757270169 | 0.408256881 |
| 10_MV+TV | 2 | 0.356902357 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.795731707 | 0.454128440 |
| 10_PV+TV | 2 | 0.356902357 | 0.777777778 | 0.192307692 | 1.000000000 | 0.396904171 | 0.810506567 | 0.477064220 |
| 10_AV+MV+PV | 3 | 0.326553402 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.758442777 | 0.385321101 |
| 10_AV+MV+TV | 3 | 0.323232323 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.760787992 | 0.431192661 |
| 10_AV+PV+TV | 3 | 0.356902357 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.856003752 | 0.431192661 |
| 10_MV+PV+TV | 3 | 0.356902357 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.814258912 | 0.454128440 |
| 10_AV+MV+PV+TV | 4 | 0.384756860 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.794324578 | 0.431192661 |
| 5_AV | 1 | 0.293333333 | 0.731481481 | 0.000000000 | 1.000000000 | 0.281639929 | 0.661350844 | 0.362385321 |
| 5_MV | 1 | 0.323232323 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.662288931 | 0.385321101 |
| 5_PV | 1 | 0.384756860 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.829502814 | 0.454128440 |
| 5_TV | 1 | 0.293333333 | 0.787037037 | 0.230769231 | 1.000000000 | 0.415976059 | 0.689962477 | 0.500000000 |
| 5_AV+MV | 2 | 0.384756860 | 0.731481481 | 0.000000000 | 1.000000000 | 0.281639929 | 0.702157598 | 0.362385321 |
| 5_AV+PV | 2 | 0.326553402 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.818949343 | 0.385321101 |
| 5_AV+TV | 2 | 0.326553402 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.740619137 | 0.408256881 |
| 5_MV+PV | 2 | 0.326553402 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.794324578 | 0.385321101 |
| 5_MV+TV | 2 | 0.326553402 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.742495310 | 0.454128440 |
| 5_PV+TV | 2 | 0.293333333 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.827861163 | 0.454128440 |
| 5_AV+MV+PV | 3 | 0.356902357 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.767823640 | 0.385321101 |
| 5_AV+MV+TV | 3 | 0.326553402 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.742260788 | 0.408256881 |
| 5_AV+PV+TV | 3 | 0.293333333 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.860225141 | 0.454128440 |
| 5_MV+PV+TV | 3 | 0.293333333 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.797842402 | 0.385321101 |
| 5_AV+MV+PV+TV | 4 | 0.293333333 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.809099437 | 0.454128440 |
| 3_AV | 1 | 0.326553402 | 0.731481481 | 0.000000000 | 1.000000000 | 0.281639929 | 0.628048780 | 0.362385321 |
| 3_MV | 1 | 0.293333333 | 0.740740741 | 0.038461538 | 1.000000000 | 0.307845480 | 0.708255159 | 0.385321101 |
| 3_PV | 1 | 0.379251701 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.795966229 | 0.431192661 |
| 3_TV | 1 | 0.326553402 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.694183865 | 0.431192661 |
| 3_AV+MV | 2 | 0.326553402 | 0.731481481 | 0.000000000 | 1.000000000 | 0.281639929 | 0.745544090 | 0.362385321 |
| 3_AV+PV | 2 | 0.356902357 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.779315197 | 0.408256881 |
| 3_AV+TV | 2 | 0.326553402 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.723499062 | 0.408256881 |
| 3_MV+PV | 2 | 0.293333333 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.768058161 | 0.454128440 |
| 3_MV+TV | 2 | 0.326553402 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.751407129 | 0.431192661 |
| 3_PV+TV | 2 | 0.326553402 | 0.768518519 | 0.153846154 | 1.000000000 | 0.376684882 | 0.774859287 | 0.454128440 |
| 3_AV+MV+PV | 3 | 0.356902357 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.766181989 | 0.408256881 |
| 3_AV+MV+TV | 3 | 0.326553402 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.724671670 | 0.408256881 |
| 3_AV+PV+TV | 3 | 0.293333333 | 0.750000000 | 0.076923077 | 1.000000000 | 0.332303732 | 0.786585366 | 0.408256881 |
| 3_MV+PV+TV | 3 | 0.293333333 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.789634146 | 0.431192661 |
| 3_AV+MV+PV+TV | 4 | 0.326553402 | 0.759259259 | 0.115384615 | 1.000000000 | 0.355197401 | 0.777908068 | 0.431192661 |
