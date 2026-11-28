"""Paired patient bootstrap intervals on predeclared conditions, no model refits."""
from pipeline import ROOT,CLASSES
import pandas as pd
import numpy as np
import json
from sklearn.metrics import f1_score

def statistics(y,p):
    q=p.argmax(1);cm=np.zeros((3,3));np.add.at(cm,(y,q),1)
    return np.array([np.divide(2*cm.diagonal(),cm.sum(0)+cm.sum(1),out=np.zeros(3),where=(cm.sum(0)+cm.sum(1))>0).mean(),cm[0,0]/max(cm[0].sum(),1),np.dot(cm.diagonal(),[5,3,1])/np.dot(cm.sum(1),[5,3,1])])
def main():
    out=ROOT/'results'; reference=pd.read_csv(out/'full_AV+MV+PV+TV_predictions.csv').sort_values('patient_id');ids=reference.patient_id.to_numpy()
    y=np.array([CLASSES.index(v) for v in reference.truth]);rng=np.random.default_rng(2028)
    # Resample patient groups, not recordings; linked repeat examinations share a cluster.
    split=pd.read_csv(out/'splits.csv').set_index('patient_id');groups=split.loc[ids,'group'].to_numpy();unique=np.unique(groups)
    draws=[np.concatenate([np.where(groups==g)[0] for g in rng.choice(unique,len(unique),replace=True)]) for _ in range(1000)]
    ref=reference[CLASSES].to_numpy();ref_stats=np.array([statistics(y[ix],ref[ix]) for ix in draws]);rows=[]
    experiments=pd.read_csv(out/'experiments.csv')
    for _,exp in experiments.iterrows():
        data=pd.read_csv(out/(exp.experiment+'_predictions.csv')).sort_values('patient_id');assert np.array_equal(ids,data.patient_id)
        p=data[CLASSES].to_numpy();values=np.array([statistics(y[ix],p[ix]) for ix in draws]);diff=values-ref_stats
        row={'experiment':exp.experiment}
        for j,name in enumerate(['macro_f1','present_sensitivity','weighted_accuracy']):
            row.update({name+'_low':np.quantile(values[:,j],.025),name+'_high':np.quantile(values[:,j],.975),name+'_delta_low':np.quantile(diff[:,j],.025),name+'_delta_high':np.quantile(diff[:,j],.975)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'bootstrap_intervals.csv',index=False)
    print('Saved 1000-draw patient-group bootstrap intervals; descriptive, no multiplicity correction.')
if __name__=='__main__':main()
