"""Summarize completed formal runs, without opening dataset arrays."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--runs',default='final_project/runs');ap.add_argument('--out',default='summary');a=ap.parse_args()
    rows=[];out=Path(a.out)
    for run in sorted(Path(a.runs).glob('*')):
        if not all((run/f).exists() for f in ('config.json','history.json','validation.json')):continue
        c=json.loads((run/'config.json').read_text());h=json.loads((run/'history.json').read_text())
        if c.get('smoke') or len(h)!=c['epochs']:continue
        v=json.loads((run/'validation.json').read_text());out.mkdir(parents=True,exist_ok=True)
        rows.append({'model':c['model'],'n':c['n'],'seed':c['seed'],'accuracy':v['metrics']['accuracy'],'nll':v['metrics']['nll']})
        fig,ax=plt.subplots();ax.plot([e['epoch'] for e in h],[e['train_nll'] for e in h],label='Training');ax.plot([e['epoch'] for e in h],[e['validation']['nll'] for e in h],label='Validation');ax.set(xlabel='Epoch',ylabel='NLL');ax.legend();fig.savefig(out/f'{run.name}-loss.png');plt.close(fig)
        cm=np.zeros((2,2),int)
        for y,p in zip(v['labels'],v['probabilities']):cm[y,np.argmax(p)]+=1
        fig,ax=plt.subplots();ax.imshow(cm);ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Apple','Star'],yticklabels=['Apple','Star'],xlabel='Predicted',ylabel='True',title='Validation')
        for i in range(2):
            for j in range(2):ax.text(j,i,str(cm[i,j]),ha='center')
        fig.savefig(out/f'{run.name}-confusion.png');plt.close(fig)
    if not rows:print('No completed formal runs; no results generated.');return
    write_csv(out/'runs.csv',rows);groups=[]
    for model,n in sorted({(r['model'],r['n']) for r in rows}):
        rs=[r for r in rows if (r['model'],r['n'])==(model,n)];seeds=[r['seed'] for r in rs]
        if len(set(seeds))!=len(seeds):raise ValueError('Duplicate seeds')
        g={'model':model,'n':n,'seed_count':len(rs),'complete_3_seeds':set(seeds)=={17,29,43}}
        for metric in ('accuracy','nll'):
            vals=[r[metric] for r in rs];g[metric+'_mean']=float(np.mean(vals));g[metric+'_std']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        groups.append(g)
    write_csv(out/'summary.csv',groups)
    fig,ax=plt.subplots()
    for model in sorted({r['model'] for r in groups}):
        gs=[g for g in groups if g['model']==model and g['complete_3_seeds']]
        if gs:ax.errorbar([g['n'] for g in gs],[g['accuracy_mean'] for g in gs],yerr=[g['accuracy_std'] for g in gs],label=model,marker='o')
    if ax.get_legend_handles_labels()[0]:ax.legend()
    ax.set(xlabel='Training samples per class',ylabel='Validation accuracy',title='Complete three-seed groups only');fig.savefig(out/'data-size.png');plt.close(fig)
if __name__=='__main__':main()
