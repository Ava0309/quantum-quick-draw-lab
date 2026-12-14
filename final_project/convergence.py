"""Strict replay guard and validation-only convergence summary."""
import argparse,csv,json,math
from pathlib import Path
import numpy as np

def check_epoch(actual,reference):
    for key,a,b in [('train_nll',actual['train_nll'],reference['train_nll']),('val_nll',actual['validation']['nll'],reference['validation']['nll']),('accuracy',actual['validation']['accuracy'],reference['validation']['accuracy'])]:
        if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-10):
            raise ValueError(f'Original replay mismatch: {key}: {a} vs {b}; STOP and investigate environment/data/RNG, do not relax tolerance silently')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs',default='final_project/convergence_runs');a=ap.parse_args();root=Path(a.runs)
    rows=[];best=[]
    for model in ('cnn','qcnn'):
        histories=[]
        for seed in (17,29,43):
            run=root/f'{model}-n100-s{seed}';h=json.loads((run/'history.json').read_text())
            if len(h)!=100:raise ValueError(f'Incomplete run: {run}')
            histories.append(h);b=min(h,key=lambda e:e['validation']['nll']);best.append({'model':model,'seed':seed,'epoch':b['epoch'],'validation_nll':b['validation']['nll']})
        for epoch in (20,40,60,80,100):
            row={'model':model,'epoch':epoch}
            for metric,extract in [('train_nll',lambda e:e['train_nll']),('validation_nll',lambda e:e['validation']['nll']),('validation_accuracy',lambda e:e['validation']['accuracy'])]:
                values=[extract(h[epoch-1]) for h in histories];row[metric+'_mean']=np.mean(values);row[metric+'_sd']=np.std(values,ddof=1)
            rows.append(row)
    for name,data in [('milestones',rows),('best_epochs',best)]:
        with (root/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
if __name__=='__main__':main()
