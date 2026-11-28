"""Supplement paired ablations with the full, more representative patient cohort."""
from pipeline import ROOT,SITES,CLASSES,patient_features,probabilities,score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
import joblib,json
import pandas as pd
import numpy as np

def main():
    split=pd.read_csv(ROOT/'results/splits.csv');features=joblib.load(ROOT/'data/features.joblib')
    X=np.array([patient_features(features[str(pid)]['None'],SITES) for pid in split.patient_id])
    tr=split.split=='train';te=split.split=='test'
    model=make_pipeline(SimpleImputer(keep_empty_features=True),RandomForestClassifier(n_estimators=200,max_leaf_nodes=45,class_weight='balanced',random_state=6789,n_jobs=2))
    model.fit(X[tr],split.label[tr]);p=probabilities(model,X[te]);metrics=score(split.label[te],p)
    (ROOT/'results/full_cohort_metrics.json').write_text(json.dumps(metrics,indent=2))
    pd.DataFrame({'patient_id':split.patient_id[te],'truth':split.label[te],**{c:p[:,i] for i,c in enumerate(CLASSES)}}).to_csv(ROOT/'results/full_cohort_predictions.csv',index=False)
    # Keep paired study model intact. Demo uses this separately documented full-cohort model.
    joblib.dump({'model':model,'sites':SITES,'classes':CLASSES},ROOT/'results/full_cohort_model.joblib')
    print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
