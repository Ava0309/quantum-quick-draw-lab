"""One model/run, explicit CLI; never opens test data."""
import argparse,json,hashlib
from pathlib import Path
import torch
from .models import QCNN,CNN,loss
from .data import load,ROOT

def evaluate(model,x,y):
    with torch.no_grad():p=torch.cat([model(b) for b in x.split(32)])
    return {'nll':loss(p,y).item(),'accuracy':(p.argmax(1)==y).double().mean().item()},p

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=['qcnn','cnn'],required=True);ap.add_argument('--n',type=int,choices=[25,100,200],required=True)
    ap.add_argument('--seed',type=int,choices=[17,29,43],required=True);ap.add_argument('--epochs',type=int,default=20);ap.add_argument('--smoke',action='store_true');ap.add_argument('--convergence',action='store_true');a=ap.parse_args()
    if a.epochs<1:ap.error('epochs must be positive')
    if a.convergence and (a.n!=100 or a.epochs!=100 or a.smoke):ap.error('convergence requires n=100, epochs=100, no smoke')
    out=ROOT/f"final_project/{'convergence_runs' if a.convergence else ('smoke_runs' if a.smoke else 'runs')}/{a.model}-n{a.n}-s{a.seed}"
    if a.smoke and a.epochs!=1:ap.error('smoke requires --epochs 1')
    if out.exists():raise ValueError('Output already exists; will not overwrite prior results')
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.manual_seed(a.seed)
    torch.use_deterministic_algorithms(True)
    x,y,ids=load('train',a.n,a.seed);vx,vy,vid=load('val');
    if a.smoke:
        x,y,ids=x[[0,a.n]],y[[0,a.n]],ids[[0,a.n]]
        vi=torch.tensor([int((vy==c).nonzero()[0]) for c in (0,1)])
        vx,vy,vid=vx[vi],vy[vi],vid[vi.numpy()]
    out.mkdir(parents=True)
    model=(QCNN() if a.model=='qcnn' else CNN()).double();opt=torch.optim.Adam(model.parameters(),lr=.01)
    config={**vars(a),'lr':.01,'batch':32,'optimizer':'Adam','dtype':'float64','training_ids':ids.tolist(),
        'torch':torch.__version__,'data_sha256':{s:hashlib.sha256((ROOT/f'data/formal/{s}.npz').read_bytes()).hexdigest() for s in ['train','val']}}
    (out/'config.json').write_text(json.dumps(config,indent=2));history=[];best=float('inf');g=torch.Generator().manual_seed(a.seed)
    reference=None
    if a.convergence:
        baseline=ROOT/f'final_project/runs/{a.model}-n100-s{a.seed}'
        original=json.loads((baseline/'config.json').read_text())
        for key,value in [('lr',.01),('batch',32),('optimizer','Adam'),('dtype','float64')]:
            if original[key]!=value:raise ValueError(f'Original configuration differs: {key}')
        if original['training_ids']!=ids.tolist():raise ValueError('Training subset differs from original')
        reference=json.loads((baseline/'history.json').read_text())
        if len(reference)!=20:raise ValueError('Expected original 20 epochs')
    for epoch in range(a.epochs):
        total=0.
        for idx in torch.randperm(len(x),generator=g).split(32):
            opt.zero_grad();l=loss(model(x[idx]),y[idx]);l.backward();opt.step();total+=l.item()*len(idx)
        metrics,_=evaluate(model,vx,vy);history.append({'epoch':epoch+1,'train_nll':total/len(x),'validation':metrics})
        if reference is not None and epoch<20:
            from .convergence import check_epoch
            try:check_epoch(history[-1],reference[epoch])
            except ValueError:
                (out/'mismatch.json').write_text(json.dumps({'actual':history[-1],'reference':reference[epoch]},indent=2))
                raise
        if metrics['nll']<best:best=metrics['nll'];torch.save(model.state_dict(),out/'best.pt')
        (out/'history.json').write_text(json.dumps(history,indent=2));print(history[-1],flush=True)
    model.load_state_dict(torch.load(out/'best.pt',weights_only=True));m,p=evaluate(model,vx,vy)
    (out/'validation.json').write_text(json.dumps({'metrics':m,'ids':vid.tolist(),'labels':vy.tolist(),'probabilities':p.tolist()},indent=2))
if __name__=='__main__':main()
