"""Run the unchanged official baseline on a small available-data smoke subset."""
from pipeline import ROOT,helper,official
from pathlib import Path
import tempfile,os,json

def main():
    complete=[]
    for path in sorted((ROOT/'data/training_data').glob('*.txt')):
        data=helper.load_patient_data(str(path))
        try:recordings=helper.load_recordings(str(path.parent),data)
        except FileNotFoundError:continue
        complete.append((path,data,recordings))
    # Smoke subset is not an evaluation result.
    chosen=complete[:60]
    assert set(helper.get_murmur(d) for _,d,_ in chosen)=={'Present','Unknown','Absent'}
    with tempfile.TemporaryDirectory() as tmp:
        for path,data,_ in chosen:
            os.symlink(path,Path(tmp)/path.name)
            for line in data.splitlines()[1:helper.get_num_locations(data)+1]:
                filename=line.split()[2];target=Path(tmp)/filename
                if not target.exists():os.symlink(path.parent/filename,target)
        modeldir=ROOT/'results/official_smoke'
        official.train_challenge_model(tmp,str(modeldir),0)
    model=official.load_challenge_model(str(modeldir),0)
    classes,labels,p=official.run_challenge_model(model,chosen[0][1],chosen[0][2],0)
    assert len(classes)==len(labels)==len(p)==5
    print(f'Official baseline smoke passed with {len(chosen)} available patient records. Training-set inference only; no accuracy claim.')
if __name__=='__main__':main()
