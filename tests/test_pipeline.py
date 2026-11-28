import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from pipeline import crop,grouped_splits,patient_features,audio_features,score

def test_center_crop_and_short_exclusion():
    x=np.arange(20000)
    assert np.array_equal(crop(x,4000,3),x[4000:16000])
    assert crop(x,4000,10) is None
    assert crop(x,4000,None) is x

def test_repeat_patients_never_cross_split():
    meta=pd.DataFrame({'Patient ID':range(150),'Additional ID':[np.nan]*150,'Murmur':(['Present','Unknown','Absent']*50)})
    meta.loc[0,'Additional ID']=3
    split,groups=grouped_splits(meta)
    assert split[0]==split[3]
    for g in set(groups):assert len(set(split[groups==g]))==1

def test_features_ignore_unselected_locations():
    a={'site':'AV','feature':np.ones(72)};b={'site':'MV','feature':np.ones(72)*999}
    np.testing.assert_equal(patient_features([a,b],['AV']),patient_features([a],['AV']))
    assert np.isfinite(audio_features(np.sin(np.arange(16000)/10),4000)).all()

def test_metrics_challenge_weighting():
    r=score(['Present','Unknown','Absent'],np.eye(3))
    assert r['weighted_accuracy']==r['present_sensitivity']==r['present_auc']==1

def test_weighted_accuracy_matches_official_evaluator():
    import importlib.util
    path=Path(__file__).resolve().parents[1]/'vendor/official-evaluation/evaluate_model.py'
    spec=importlib.util.spec_from_file_location('challenge_evaluator',path)
    evaluator=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluator)
    from pipeline import CLASSES
    y=['Present','Present','Unknown','Unknown','Absent','Absent']
    p=np.eye(3)[[0,2,1,0,2,1]]
    onehot=np.eye(3)[[CLASSES.index(c) for c in y]]
    assert np.isclose(score(y,p)['weighted_accuracy'],evaluator.compute_weighted_accuracy(onehot,p,CLASSES))
