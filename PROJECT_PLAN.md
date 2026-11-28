# AI-Based Heart Murmur Screening

Objective: quantify the effect of recording duration and auscultation locations using real CirCor data, reproducible patient-level evaluation and a local demonstration. University report deferred.

1. Inspect Mac and source repositories; isolate Python dependencies.
2. Download CirCor 1.0.3 audio and metadata, verifying official SHA256 values.
3. Reproduce official challenge random-forest baseline unchanged on a saved patient split.
4. Train a small spectral random forest for systematic audio experiments. This is a new baseline, not a reproduction of DBRes or SpectroHeart.
5. Compare full, 10, 5, 3 second center crops and all 15 nonempty subsets of AV/MV/PV/TV. Retrain each condition with identical hyperparameters. Use fixed, paired complete-site/length-eligible cohorts.
6. Report patient metrics, coverage, predictions, plots and paired bootstrap uncertainty; rank subsets using validation only.
7. Test data separation, cropping, metrics, model serialization and demo interaction. Launch Streamlit locally.

No paid services or pretrained weights are used. No results are assumed in advance. This is a research prototype, not a clinical screening device.
