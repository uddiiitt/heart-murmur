"""Verify saved artifacts and exercise the actual Streamlit script."""
from pipeline import ROOT,CLASSES,patient_features,audio_features,probabilities
import pandas as pd
import numpy as np
import soundfile as sf
import joblib
from streamlit.testing.v1 import AppTest

def main():
    split=pd.read_csv(ROOT/'results/splits.csv')
    assert split.groupby('group').split.nunique().max()==1
    exp=pd.read_csv(ROOT/'results/experiments.csv');assert len(exp)==60
    ids=None
    for path in (ROOT/'results').glob('*_predictions.csv'):
        p=pd.read_csv(path)
        assert np.allclose(p[CLASSES].sum(axis=1),1)
        assert np.isfinite(p[CLASSES]).all().all()
        assert set(p.patient_id)<=set(split[split.split=='test'].patient_id)
        if path.name=='full_cohort_predictions.csv':
            assert set(p.patient_id)==set(split[split.split=='test'].patient_id)
        else:
            if ids is None:ids=set(p.patient_id)
            assert set(p.patient_id)==ids
    bundle=joblib.load(ROOT/'results/full_cohort_model.joblib')
    first=next((ROOT/'data/training_data').glob('*_AV.wav'));x,fs=sf.read(first)
    feature=patient_features([{'site':'AV','feature':audio_features(x,fs)}],bundle['sites'])
    p=probabilities(bundle['model'],feature[None,:]);assert np.isfinite(p).all() and np.allclose(p.sum(),1)
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    assert not app.exception
    app.checkbox[0].uncheck().run(timeout=30)
    assert app.button[0].disabled
    app.checkbox[0].check().run(timeout=30)
    assert not app.exception and not app.button[0].disabled
    app.button[0].click().run(timeout=30)
    assert not app.exception
    assert any(item.value.startswith('Model output: ') for item in app.subheader)
    print('Validated 60 experiments, patient separation, paired predictions, saved-model inference and Streamlit example selection and analysis button.')
if __name__=='__main__':main()
