import json
import numpy as np
import pytest
import torch
from .demo import preprocess
from .evaluate_test import restore
from .data import ROOT

def test_preprocess():
    with pytest.raises(ValueError):preprocess(np.full((256,256,3),255,dtype=np.uint8))
    image=np.full((256,256,3),255,dtype=np.uint8);image[80:160,100:150]=0
    x=preprocess(image);assert x.shape==(1,16,16);torch.testing.assert_close(x.norm(),torch.tensor(1.,dtype=torch.float64))

def test_smoke_checkpoints():
    for name in ('cnn','qcnn'):
        run=ROOT/f'final_project/smoke_runs/{name}-n25-s17'
        if not run.exists():pytest.skip('Run the explicit smoke commands first')
        with pytest.raises(ValueError):restore(run)
        model,c=restore(run,allow_smoke=True)
        assert len(json.loads((run/'history.json').read_text()))==1
        assert len(c['training_ids'])==2

def test_summary_fixture(tmp_path,monkeypatch):
    from .summarize import main
    import sys
    run=tmp_path/'runs'/'fixture';run.mkdir(parents=True)
    (run/'config.json').write_text(json.dumps({'model':'cnn','n':25,'seed':17,'epochs':1}))
    (run/'history.json').write_text(json.dumps([{'epoch':1,'train_nll':.7,'validation':{'nll':.6}}]))
    (run/'validation.json').write_text(json.dumps({'metrics':{'accuracy':1.,'nll':.6},'labels':[0,1],'probabilities':[[.8,.2],[.2,.8]]}))
    out=tmp_path/'out';monkeypatch.setattr(sys,'argv',['summary','--runs',str(tmp_path/'runs'),'--out',str(out)]);main()
    assert (out/'runs.csv').exists() and (out/'fixture-confusion.png').exists()
    assert 'False' in (out/'summary.csv').read_text()

def test_empty_editor_payload():
    with pytest.raises(ValueError):preprocess({'composite':None})
