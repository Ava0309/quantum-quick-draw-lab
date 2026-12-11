from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
def load(split,n=None,seed=17):
    if split not in ('train','val'):raise ValueError('This version only permits training/validation; test requires a later explicit evaluation decision.')
    with np.load(ROOT/f'data/formal/{split}.npz') as d:
        ids=np.flatnonzero(np.isin(d['y'],[0,2]))
        if n is not None:
            rng=np.random.default_rng(seed)
            ids=np.concatenate([rng.permutation(ids[d['y'][ids]==c])[:n] for c in (0,2)])
        return torch.tensor(d['x'][ids,-1],dtype=torch.float64),torch.tensor((d['y'][ids]==2).astype('int64')),d['key_id'][ids].copy()
