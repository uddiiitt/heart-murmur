"""Patient-level audio baseline. No murmur-location or outcome fields enter features."""
from pathlib import Path
import sys,json,itertools,hashlib
import numpy as np
import pandas as pd
import soundfile as sf
from inference import ROOT, CLASSES, SITES, audio_features, patient_features, probabilities
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,roc_auc_score,roc_curve
import joblib
sys.path.insert(0,str(ROOT/'vendor/official-baseline'))
import team_code as official
import helper_code as helper
DURATIONS=[None,10,5,3]

#trim1
def crop(x,fs,duration):
    if duration is None:return x
    n=int(duration*fs)
    if len(x)<n: return None
    start=(len(x)-n)//2
    return x[start:start+n]

def grouped_splits(meta):
    # Union patient aliases (repeat examinations) before splitting.
    parent={str(i):str(i) for i in meta['Patient ID']}
    def find(i):
        parent.setdefault(i,i)
        if parent[i]!=i:parent[i]=find(parent[i])
        return parent[i]
    for _,r in meta.iterrows():
        if pd.notna(r['Additional ID']):
            a=str(r['Patient ID']);b=str(int(float(r['Additional ID'])));parent[find(a)]=find(b)
    groups=np.array([find(str(i)) for i in meta['Patient ID']])
    y=meta.Murmur.to_numpy()
    outer=StratifiedGroupKFold(5,shuffle=True,random_state=2026)
    dev,test=next(outer.split(meta,y,groups))
    inner=StratifiedGroupKFold(4,shuffle=True,random_state=2027)
    tr,va=next(inner.split(meta.iloc[dev],y[dev],groups[dev]))
    split=np.full(len(meta),'test',dtype=object);split[dev[tr]]='train';split[dev[va]]='validation'
    assert all(not(set(groups[split==a])&set(groups[split==b])) for a,b in itertools.combinations(set(split),2))
    return split,groups

def score(y,p):
    yi=np.array([CLASSES.index(v) for v in y]);pred=p.argmax(axis=1)
    cm=confusion_matrix(yi,pred,labels=range(3))
    weights=np.array([5,3,1]); recall=np.divide(cm.diagonal(),cm.sum(1),out=np.zeros(3),where=cm.sum(1)>0)
    result=dict(accuracy=accuracy_score(yi,pred),balanced_accuracy=balanced_accuracy_score(yi,pred),macro_f1=f1_score(yi,pred,labels=range(3),average='macro',zero_division=0),weighted_accuracy=float(np.dot(cm.diagonal(),weights)/np.dot(cm.sum(1),weights)),present_sensitivity=float(recall[0]),present_specificity=float(cm[1:,1:].sum()/cm[1:,:].sum()),present_auc=roc_auc_score(yi==0,p[:,0]),n=len(y),confusion=cm.tolist())
    return result

def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=ROOT/'results';out.mkdir(exist_ok=True)
    meta=pd.read_csv(ROOT/'data/training_data.csv')
    split,groups=grouped_splits(meta)
    pd.DataFrame({'patient_id':meta['Patient ID'],'group':groups,'label':meta.Murmur,'split':split}).to_csv(out/'splits.csv',index=False)
    cache=ROOT/'data/features.joblib'
    if cache.exists(): all_records=joblib.load(cache)
    else:
        all_records={}
        for count,(_,r) in enumerate(meta.iterrows(),1):
            pid=str(r['Patient ID']); variants={str(d):[] for d in DURATIONS}
            for path in sorted((ROOT/'data/training_data').glob(pid+'_*.wav')):
                x,fs=sf.read(path);site=path.stem.split('_')[1]
                for d in DURATIONS:
                    segment=crop(x,fs,d)
                    if segment is not None:variants[str(d)].append({'site':site,'feature':audio_features(segment,fs),'seconds':len(segment)/fs})
            if not variants['None']:raise ValueError('Missing patient audio '+pid)
            all_records[pid]=variants
            if count%100==0:print('Features',count,flush=True)
        joblib.dump(all_records,cache)
    # Paired duration cohort: every available standard-site recording has >=10s.
    eligible=np.array([set(SITES).issubset({r['site'] for r in all_records[str(pid)]['None']}) and all(len(all_records[str(pid)][str(d)])==len(all_records[str(pid)]['None']) for d in DURATIONS) for pid in meta['Patient ID']])
    pd.DataFrame({'patient_id':meta['Patient ID'],'complete_sites_and_duration_eligible':eligible}).to_csv(out/'eligibility.csv',index=False)
    results=[]
    # All nonempty subsets, predeclared. Validation alone ranks subsets.
    subsets=[list(c) for n in range(1,5) for c in itertools.combinations(SITES,n)]
    for d in DURATIONS:
        for sites in subsets:
            X=np.array([patient_features(all_records[str(pid)][str(d)],sites) for pid in meta['Patient ID']])
            available=np.array([any(r['site'] in sites for r in all_records[str(pid)][str(d)]) for pid in meta['Patient ID']])
            # Same paired cohort for every duration; missing selected sites get explicit indicator.
            tr=(split=='train')&eligible;va=(split=='validation')&eligible;te=(split=='test')&eligible
            model=make_pipeline(SimpleImputer(keep_empty_features=True),RandomForestClassifier(n_estimators=200,max_leaf_nodes=45,class_weight='balanced',random_state=6789,n_jobs=2))
            model.fit(X[tr],meta.Murmur[tr])
            vp=probabilities(model,X[va]);tp=probabilities(model,X[te])
            name=f'{d or "full"}_{"+".join(sites)}'
            row={'experiment':name,'duration':d or 'full','sites':'+'.join(sites),'train_n':int(tr.sum()),'validation_n':int(va.sum()),'test_coverage':float(available[te].mean()),'validation_macro_f1':score(meta.Murmur[va],vp)['macro_f1'],**score(meta.Murmur[te],tp)}
            results.append(row)
            pd.DataFrame({'patient_id':meta['Patient ID'][te],'truth':meta.Murmur[te],**{c:tp[:,i] for i,c in enumerate(CLASSES)}}).to_csv(out/(name+'_predictions.csv'),index=False)
            if d is None and sites==SITES:
                joblib.dump({'model':model,'sites':sites,'classes':CLASSES},out/'demo_model.joblib')
                fig,ax=plt.subplots();ax.imshow(np.array(row['confusion']),cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='Actual',title='Patient test set: full duration, all sites')
                for i,j in itertools.product(range(3),repeat=2):ax.text(j,i,row['confusion'][i][j],ha='center')
                fig.tight_layout();fig.savefig(out/'confusion.png');plt.close(fig)
                fpr,tpr,_=roc_curve(meta.Murmur[te]=='Present',tp[:,0]);fig,ax=plt.subplots();ax.plot(fpr,tpr,label=f'AUC {row["present_auc"]:.3f}');ax.plot([0,1],[0,1],'--');ax.set(xlabel='False positive rate',ylabel='Sensitivity',title='Present versus rest');ax.legend();fig.savefig(out/'roc.png');plt.close(fig)
            print(name,round(row['macro_f1'],3),flush=True)
    frame=pd.DataFrame(results);frame.to_csv(out/'experiments.csv',index=False)
    chosen=frame.sort_values('validation_macro_f1',ascending=False).iloc[0].experiment
    (out/'selection.json').write_text(json.dumps({'selected_on_validation':chosen,'paired_eligible_patients':int(eligible.sum()),'total_patients':len(meta),'seed':2026},indent=2))
    full=frame[frame.sites=='+'.join(SITES)]
    fig,ax=plt.subplots();ax.plot(full.duration.astype(str),full.macro_f1,'o-',label='Macro F1');ax.plot(full.duration.astype(str),full.present_sensitivity,'o-',label='Present sensitivity');ax.set(xlabel='Seconds per recording (center crop)',ylabel='Patient test score',ylim=(0,1));ax.legend();fig.tight_layout();fig.savefig(out/'duration.png');plt.close(fig)
    loc=frame[frame.duration=='full'].sort_values('validation_macro_f1',ascending=False)
    fig,ax=plt.subplots(figsize=(10,5));ax.bar(loc.sites,loc.macro_f1);ax.tick_params(axis='x',rotation=65);ax.set(ylabel='Test macro F1',title='Location subsets ordered by validation macro F1');fig.tight_layout();fig.savefig(out/'locations.png');plt.close(fig)
    # Run original official model unchanged, using only training patients.
    import tempfile,os
    with tempfile.TemporaryDirectory() as tmp:
        for pid in meta['Patient ID'][split=='train']:
            for path in (ROOT/'data/training_data').glob(str(pid)+'*'):
                if path.stem.split('_')[0]==str(pid):os.symlink(path,Path(tmp)/path.name)
        official.train_challenge_model(tmp,str(out/'official_model'),0)
    baseline=official.load_challenge_model(str(out/'official_model'),0);pred=[];truth=[]
    for _,r in meta[(split=='test')&eligible].iterrows():
        data=helper.load_patient_data(str(ROOT/'data/training_data'/f'{r["Patient ID"]}.txt'))
        recordings=helper.load_recordings(str(ROOT/'data/training_data'),data)
        classes,labels,p=official.run_challenge_model(baseline,data,recordings,0)
        pred.append(p[:3]);truth.append(r.Murmur)
    (out/'official_metrics.json').write_text(json.dumps(score(truth,np.array(pred)),indent=2))
    print('Complete. Results saved.',flush=True)
if __name__=='__main__':main()
