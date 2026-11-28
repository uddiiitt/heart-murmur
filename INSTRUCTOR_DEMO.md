# Instructor walkthrough

**Research question:** How does reducing heart-sound recording time or the number of chest locations affect murmur detection?

1. **Run the demo.** In VS Code, use **Terminal → Run Task → Run heart murmur demo**, then open http://127.0.0.1:8502. Select a held-out example and analyze it. Open **Duration and locations** and compare all four sites with a single site.
2. **Show how the code works.** Start in `inference.py` with `audio_features()` and `patient_features()`. Then open `pipeline.py` and show `grouped_splits()`, which keeps linked records together. Show the duration and site loops in `main()`, which train one model per condition with a shared test cohort.
3. **Show measured results.** Open `results/RESULTS.md`. The paired study used 108 test records and only three Unknown cases. All four sites with five-second crops matched the full recording on macro F1 in this split. The uncertainty and small counts limit what this comparison can establish.
4. **Explain the follow-up.** Open `improve_model.py`. Logistic regression was selected by validation average precision. Its three-class sensitivity rose from 36.6% to 58.5%, and macro F1 rose from 0.517 to 0.557. Specificity fell from 95.3% to 82.6%. The exploratory threshold reached 87.8% sensitivity and 40.3% specificity. It was fit on validation and assessed on the previously used internal test split. Then show `results/ROBUSTNESS.md`: across five folds, logistic regression still had higher sensitivity but its macro F1 was lower than the forest’s. In the broader duration check, five seconds scored below full length.
5. **Show that someone else can rerun it.** Open `README.md` and `ATTRIBUTION.md`. Run the **Run project checks** task. The public demo uses a small package with three examples, while the local project reproduces the experiments from the official dataset.

The three-class demo shows the logistic regression scores. The low threshold is shown separately as an experiment. The 60-condition duration and location study uses the original audio random forest. 
