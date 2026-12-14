"""Explicit final evaluation; no optimization or checkpoint selection."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from .data import ROOT
from .models import CNN,QCNN
from .train import evaluate

def restore(run,allow_smoke=False):
    run=Path(run);config=json.loads((run/'config.json').read_text())
    history=json.loads((run/'history.json').read_text())
    if config.get('smoke') and not allow_smoke:raise ValueError('Smoke checkpoint is not a trained final model')
    if len(history)!=config['epochs'] or not (run/'validation.json').exists():raise ValueError('Training run is incomplete')
    model={'cnn':CNN,'qcnn':QCNN}[config['model']]().double()
    model.load_state_dict(torch.load(run/'best.pt',map_location='cpu',weights_only=True));model.eval()
    return model,config

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);a=ap.parse_args();run=Path(a.run)
    out=run/'test.json'
    if out.exists():raise ValueError('Refusing to overwrite test evaluation')
    model,config=restore(run);torch.set_num_threads(1)
    path=ROOT/'data/formal/test.npz'
    with np.load(path) as z:
        mask=np.isin(z['y'],[0,2])
        x=torch.tensor(z['x'][mask,-1],dtype=torch.float64);y=torch.tensor((z['y'][mask]==2).astype('int64'));ids=z['key_id'][mask].tolist()
    metrics,p=evaluate(model,x,y)
    cm=np.zeros((2,2),dtype=int)
    for truth,pred in zip(y.tolist(),p.argmax(1).tolist()):cm[truth,pred]+=1
    metrics['confusion_matrix']=cm.tolist()
    out.write_text(json.dumps({'metrics':metrics,'ids':ids,'labels':y.tolist(),'probabilities':p.tolist(),'checkpoint_sha256':hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),'test_sha256':hashlib.sha256(path.read_bytes()).hexdigest()},indent=2))
    print(metrics)
if __name__=='__main__':main()
