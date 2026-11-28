from pipeline import ROOT,CLASSES
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix,roc_curve,roc_auc_score

def main():
    out=ROOT/'results';exp=pd.read_csv(out/'experiments.csv');ci=pd.read_csv(out/'bootstrap_intervals.csv').set_index('experiment')
    subset=exp[exp.sites=='AV+MV+PV+TV']
    fig,ax=plt.subplots(figsize=(7,4.5))
    for shift,metric,label in [(-.05,'macro_f1','Macro F1'),(.05,'present_sensitivity','Present sensitivity')]:
        point=subset[metric].to_numpy();lo=ci.loc[subset.experiment,metric+'_low'].to_numpy();hi=ci.loc[subset.experiment,metric+'_high'].to_numpy()
        ax.errorbar(np.arange(4)+shift,point,yerr=np.array([np.maximum(0,point-lo),np.maximum(0,hi-point)]),fmt='o-',capsize=4,label=label)
    ax.set(xticks=np.arange(4),xticklabels=['Full','10','5','3'],xlabel='Seconds per recording (center crop)',ylabel='Patient test score',ylim=(0,1),title='Paired cohort: 108 test records; 95% bootstrap intervals');ax.legend();fig.tight_layout();fig.savefig(out/'duration.png',dpi=150);plt.close(fig)
    data=pd.read_csv(out/'full_cohort_predictions.csv');truth=np.array([CLASSES.index(v) for v in data.truth]);p=data[CLASSES].to_numpy();cm=confusion_matrix(truth,p.argmax(1),labels=range(3))
    fig,ax=plt.subplots();ax.imshow(cm,cmap='Blues');ax.set(xticks=range(3),yticks=range(3),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Predicted',ylabel='Reference annotation',title='Full-cohort baseline: 190 held-out records')
    for i in range(3):
        for j in range(3):ax.text(j,i,str(cm[i,j]),ha='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    fig.tight_layout();fig.savefig(out/'full_cohort_confusion.png',dpi=150);plt.close(fig)
    fpr,tpr,_=roc_curve(truth==0,p[:,0]);fig,ax=plt.subplots();ax.plot(fpr,tpr,label=f'Present-vs-rest AUC {roc_auc_score(truth==0,p[:,0]):.3f}');ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False positive rate',ylabel='Present sensitivity',title='Full-cohort baseline: internal test ROC');ax.legend();fig.tight_layout();fig.savefig(out/'full_cohort_roc.png',dpi=150);plt.close(fig)
if __name__=='__main__':main()
