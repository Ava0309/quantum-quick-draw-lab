import json,csv,hashlib,sys
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
root=Path.cwd();out=root/'final_project/reports/audit';out.mkdir(exist_ok=True);rows=[];trends=[]
for run in sorted((root/'final_project/runs').iterdir()):
 c=json.loads((run/'config.json').read_text());h=json.loads((run/'history.json').read_text())
 trends.append({'run':run.name,'best_epoch':min(h,key=lambda e:e['validation']['nll'])['epoch'],'train_first':h[0]['train_nll'],'train_last':h[-1]['train_nll'],'val_first':h[0]['validation']['nll'],'val_last':h[-1]['validation']['nll']})
 for split in ('validation','test'):
  r=json.loads((run/f'{split}.json').read_text());p=np.array(r['probabilities']);y=np.array(r['labels']);assert np.allclose(p.sum(1),1) and (p>=0).all();acc=(p.argmax(1)==y).mean();nll=-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean();assert np.isclose(acc,r['metrics']['accuracy']) and np.isclose(nll,r['metrics']['nll']);cm=np.zeros((2,2),int);np.add.at(cm,(y,p.argmax(1)),1)
  if 'confusion_matrix' in r['metrics']:assert cm.tolist()==r['metrics']['confusion_matrix']
  rows.append(dict(model=c['model'],n=c['n'],seed=c['seed'],split=split,accuracy=acc,nll=nll,cm=cm.tolist()))
for name,rs in [('recomputed',rows),('convergence',trends)]:
 with (out/f'{name}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rs[0]);w.writeheader();w.writerows(rs)
groups=[]
for model in ('cnn','qcnn'):
 for n in (25,100,200):
  for split in ('validation','test'):
   rs=[r for r in rows if (r['model'],r['n'],r['split'])==(model,n,split)];groups.append(dict(model=model,n=n,split=split,**{f'{k}_{stat}':float(fn([r[k] for r in rs])) for k in ('accuracy','nll') for stat,fn in [('mean',np.mean),('sd',lambda x:np.std(x,ddof=1))]}))
(out/'statistics.json').write_text(json.dumps(groups,indent=2));print(json.dumps(trends[-6:],indent=2))
# Deterministic first ten per class, not cherry-picked by appearance or performance.
z=np.load(root/'data/formal/train.npz');selected=[]
rawroot=Path('/Users/nccuphysics/computation/quantum-quick-draw-lab/data/formal_sample')
for label,cat in [(0,'apple'),(2,'star')]:
 ids=np.flatnonzero(z['y']==label)[:10];wanted=set(z['key_id'][ids]);records={}
 for line in (rawroot/f'{cat}.ndjson').open():
  r=json.loads(line)
  if str(r['key_id']) in wanted:records[str(r['key_id'])]=r
 fig,axes=plt.subplots(10,4,figsize=(9,22))
 for row,idx in enumerate(ids):
  key=str(z['key_id'][idx]);selected.append({'class':cat,'id':key});strokes=records[key]['drawing'];points=np.array([(x,y) for st in strokes for x,y in zip(st[0],st[1])]);center=(points.min(0)+points.max(0))/2;span=max(np.ptp(points,axis=0).max(),1)
  rendered=[]
  for size in (16,32,64):
   # Scale geometry and pen together: isolate resolution, keep physical FOV fixed.
   scale=size/16;im=Image.new('L',(size*4,size*4));pen=ImageDraw.Draw(im)
   for st in strokes:
    xy=[tuple(((np.array([x,y])-center)/span*12+7.5)*4*scale) for x,y in zip(st[0],st[1])]
    if len(xy)>1:pen.line(xy,fill=255,width=round(4*scale),joint='curve')
    elif xy:
     x,y=xy[0];pen.ellipse((x-2*scale,y-2*scale,x+2*scale,y+2*scale),fill=255)
   rendered.append(np.asarray(im.resize((size,size),Image.Resampling.LANCZOS),dtype=float)/255)
  assert np.allclose(rendered[0]/np.linalg.norm(rendered[0]),z['x'][idx,-1])
  for col,a in enumerate([rendered[0],z['x'][idx,-1],rendered[1],rendered[2]]):
   axes[row,col].imshow(a,cmap='gray',vmin=0,vmax=1,interpolation='nearest');axes[row,col].axis('off');axes[row,col].set_title(f'{key[-6:]} '+['16 raw','16 L2','32 raw','64 raw'][col],fontsize=8)
 fig.tight_layout();fig.savefig(out/f'{cat}-resolution.png');plt.close(fig)
(out/'selected-training-ids.json').write_text(json.dumps(selected,indent=2))
print('36 result files verified; 20 training renders match exactly')
