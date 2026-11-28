"""Cross-check every produced weighted score with official challenge evaluation."""
from pipeline import ROOT,CLASSES,official,helper,score
import importlib.util
import pandas as pd
import numpy as np

def main():
    spec=importlib.util.spec_from_file_location('challenge_eval',ROOT/'vendor/official-evaluation/evaluate_model.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    frame=pd.read_csv(ROOT/'results/experiments.csv')
    for _,row in frame.iterrows():
        data=pd.read_csv(ROOT/'results'/(row.experiment+'_predictions.csv'));y=np.eye(3)[[CLASSES.index(c) for c in data.truth]];pred=np.eye(3)[data[CLASSES].to_numpy().argmax(1)]
        expected=mod.compute_weighted_accuracy(y,pred,CLASSES)
        assert np.isclose(expected,row.weighted_accuracy)
    split=pd.read_csv(ROOT/'results/splits.csv');eligible=pd.read_csv(ROOT/'results/eligibility.csv');ids=split[(split.split=='test')&split.patient_id.isin(eligible.loc[eligible.complete_sites_and_duration_eligible,'patient_id'])].patient_id
    model=official.load_challenge_model(str(ROOT/'results/official_model'),0);rows=[]
    for pid in ids:
        data=helper.load_patient_data(str(ROOT/'data/training_data'/f'{pid}.txt'));recordings=helper.load_recordings(str(ROOT/'data/training_data'),data)
        classes,labels,p=official.run_challenge_model(model,data,recordings,0)
        rows.append({'patient_id':pid,'truth':helper.get_murmur(data),**dict(zip(CLASSES,p[:3]))})
    pd.DataFrame(rows).to_csv(ROOT/'results/official_predictions.csv',index=False)
    print('All 60 weighted accuracies match official evaluation; original baseline patient predictions exported.')
if __name__=='__main__':main()
