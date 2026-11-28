from pipeline import ROOT
import pandas as pd
import json,platform,sys,hashlib,subprocess

def main():
    out=ROOT/'results';frame=pd.read_csv(out/'experiments.csv');interval=pd.read_csv(out/'bootstrap_intervals.csv').set_index('experiment')
    full=frame[frame.experiment=='full_AV+MV+PV+TV'].iloc[0];official=json.loads((out/'official_metrics.json').read_text());selection=json.loads((out/'selection.json').read_text())
    splits=pd.read_csv(out/'splits.csv');elig=pd.read_csv(out/'eligibility.csv');cohort=splits.merge(elig,on='patient_id');counts=pd.crosstab(cohort.loc[cohort.complete_sites_and_duration_eligible,'split'],cohort.loc[cohort.complete_sites_and_duration_eligible,'label'])
    notes=['# Real run results','',f'CirCor v1.0.3. {selection["total_patients"]} patient records; {selection["paired_eligible_patients"]} qualify for paired duration and complete-location comparisons.','', 'Eligible patient counts:','',counts.to_markdown(),'',f'Full duration / all four sites: test n={int(full.n)}, macro F1={full.macro_f1:.3f}, Present sensitivity={full.present_sensitivity:.3f}, specificity={full.present_specificity:.3f}, Present ROC AUC={full.present_auc:.3f}, weighted accuracy={full.weighted_accuracy:.3f}.','',f'Official unchanged baseline on paired test cohort: macro F1={official["macro_f1"]:.3f}, Present sensitivity={official["present_sensitivity"]:.3f}, weighted accuracy={official["weighted_accuracy"]:.3f}. Official baseline trains on all training patients and uses demographics, so this is contextual.','',f'Configuration ranked first using validation macro F1 only: {selection["selected_on_validation"]}. The ranked subset remains part of the original study.','', 'Duration experiments (same patients, all four locations):','']
    cols=['duration','n','macro_f1','present_sensitivity','present_auc','weighted_accuracy'];notes.append(frame[frame.sites=='AV+MV+PV+TV'][cols].to_markdown(index=False,floatfmt='.3f'))
    notes+=['','Full/all-site 95% percentile bootstrap intervals (1000 patient-group draws):','']
    for metric in ['macro_f1','present_sensitivity','weighted_accuracy']:
        ci=interval.loc[full.experiment];notes.append(f'- {metric}: {ci[metric+"_low"]:.3f} to {ci[metric+"_high"]:.3f}')
    notes+=['','These are exploratory internal-test results, not clinical validation or official Challenge test results. A small Unknown class, a single split, complete-site eligibility and one crop position limit conclusions. Full per-condition metrics, predictions and paired-difference intervals are supplied. No noninferiority claim is justified by point estimates alone.','', 'Validation: patient separation, paired IDs, valid probability arrays, reloaded model inference, Streamlit example selection and analysis button exercised by validate.py. Five unit checks include comparison to the official evaluator.']
    fullcohort=json.loads((out/'full_cohort_metrics.json').read_text())
    notes+=['','## Full cohort baseline and demo','',f'Trained on all 563 training records; tested on all 190 held-out records. Macro F1={fullcohort["macro_f1"]:.3f}; Present sensitivity={fullcohort["present_sensitivity"]:.3f}; specificity={fullcohort["present_specificity"]:.3f}; Present AUC={fullcohort["present_auc"]:.3f}. This separately saved model is the original full-cohort baseline.','', 'The paired experiment cohort has only 4 Unknown training, 4 Unknown validation and 3 Unknown test records. Its three-class metrics cannot support strong conclusions about Unknown. Full-cohort evaluation has 20 Unknown test records. Neither model is clinically validated.']
    followup_path = out / "model_followup.json"
    if followup_path.exists():
        followup = json.loads(followup_path.read_text())
        candidate = followup["test_three_class"]
        threshold = followup["test_threshold"]
        comparison = pd.DataFrame([
            {"Model": name, "Macro F1": metrics["macro_f1"],
             "Present sensitivity": metrics["present_sensitivity"],
             "Specificity": metrics["present_specificity"], "Present AUC": metrics["present_auc"]}
            for name, metrics in [("Original random forest", fullcohort), (followup["model"], candidate)]
        ])
        notes.extend([
            "", "## Model follow-up for the demonstration", "",
            f'{followup["model"]} had the highest validation average precision for Present '
            f'({followup["validation_average_precision"][followup["model"]]:.3f}) and powers the demo.',
            "", comparison.to_markdown(index=False, floatfmt=".3f"), "",
            f'A binary threshold set on validation detected {threshold["detected"]}/{threshold["present"]} '
            f'murmurs at {threshold["specificity"]:.1%} specificity on test. '
            f'It flagged {threshold["false_positives"]} records labeled Absent or Unknown. '
            'The live demo uses the highest of the three class scores. This exploratory analysis reused '
            'the previously reported internal test split. The 60 duration and location results use the original forest.',
        ])
    (out/'RESULTS.md').write_text('\n'.join(notes)+'\n')
    provenance={'python':sys.version,'platform':platform.platform(),'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')},'dataset_manifest_sha256':hashlib.sha256((ROOT/'data/SHA256SUMS.txt').read_bytes()).hexdigest(),'source_commits':{p.name:subprocess.check_output(['git','-C',str(p),'rev-parse','HEAD'],text=True).strip() for p in (ROOT/'vendor').iterdir() if (p/'.git').exists()}}
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print('\n'.join(notes[:9]))
if __name__=='__main__':main()
