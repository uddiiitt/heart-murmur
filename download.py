"""Download only metadata and audio needed; verify official SHA256 hashes."""
from pathlib import Path
import urllib.request, hashlib, concurrent.futures, time, threading
import requests
LOCAL=threading.local()
ROOT=Path(__file__).parent/'data'
BASE='https://physionet.org/files/circor-heart-sound/1.0.3/'
def fetch(name, expected=None):
    target=ROOT/name
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists() and (expected is None or hashlib.sha256(target.read_bytes()).hexdigest()==expected): return
    for attempt in range(6):
        try:
            if not hasattr(LOCAL,'session'): LOCAL.session=requests.Session()
            r=LOCAL.session.get(BASE+name,timeout=90);r.raise_for_status();content=r.content
            if expected and hashlib.sha256(content).hexdigest()!=expected: raise ValueError('Checksum mismatch: '+name)
            temp=target.with_suffix(target.suffix+'.part');temp.write_bytes(content);temp.replace(target);return
        except Exception:
            if attempt==5: raise
            time.sleep(2**attempt)
def main():
    for name in ['SHA256SUMS.txt','training_data.csv','LICENSE.txt','RECORDS']: fetch(name)
    tasks=[]
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        digest,name=line.split(maxsplit=1); name=name.lstrip('*')
        if name.startswith('training_data/') and name.endswith(('.wav','.txt')): tasks.append((name,digest))
    print(f'Verifying/downloading {len(tasks)} audio and patient files',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as pool:
        for i,_ in enumerate(pool.map(lambda pair:fetch(*pair),tasks),1):
            if i%100==0: print(f'{i}/{len(tasks)} verified',flush=True)
    for line in (ROOT/'SHA256SUMS.txt').read_text().splitlines():
        digest,name=line.split(maxsplit=1);name=name.lstrip('*')
        if name in ['training_data.csv','LICENSE.txt','RECORDS']: fetch(name,digest)
    print('Download verified.',flush=True)
if __name__=='__main__': main()
