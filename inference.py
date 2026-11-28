"""Feature extraction and prediction shared by the study and demo."""
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parent
CLASSES = ["Present", "Unknown", "Absent"]
SITES = ["AV", "MV", "PV", "TV"]

def audio_features(x,fs):
    x=np.asarray(x,dtype=float)
    if x.ndim!=1 or len(x)<fs or not np.all(np.isfinite(x)):raise ValueError('Audio must be finite mono audio of at least one second.')
    x=x-x.mean(); x=x/(np.sqrt(np.mean(x*x))+1e-10)
    f,t,s=signal.spectrogram(x,fs,nperseg=int(.064*fs),noverlap=int(.032*fs))
    edges=np.geomspace(20,min(1800,fs/2),25)
    bands=np.array([s[(f>=lo)&(f<hi)].mean(axis=0) if np.any((f>=lo)&(f<hi)) else np.zeros(len(t)) for lo,hi in zip(edges[:-1],edges[1:])])
    bands=np.log10(bands+1e-10)
    return np.r_[bands.mean(axis=1),bands.std(axis=1),np.quantile(bands,.9,axis=1)-np.quantile(bands,.1,axis=1)]

def patient_features(records,sites):
    rows=[]
    for site in SITES:
        values=[r['feature'] for r in records if r['site']==site and site in sites]
        rows.append(np.r_[1,np.mean(values,axis=0)] if values else np.r_[0,np.full(72,np.nan)])
    return np.concatenate(rows)

def probabilities(model,X):
    raw=model.predict_proba(X); classes=model.steps[-1][1].classes_
    return raw[:,[list(classes).index(c) for c in CLASSES]]

