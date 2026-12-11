import ast
from pathlib import Path
import numpy as np
import torch
import pennylane as qml
from final_project import circuit
from final_project.models import QCNN,CNN,loss

P=Path(__file__).parent

def test_copied_functions_and_gate_tape():
    original={n.name:ast.dump(n,include_attributes=False) for n in ast.parse((P/'vendor/QCNN_circuit.py').read_text()).body if isinstance(n,ast.FunctionDef)}
    for n in ast.parse((P/'circuit.py').read_text()).body:
        if isinstance(n,ast.FunctionDef):assert ast.dump(n,include_attributes=False)==original[n.name]
    w=np.arange(24)/10
    with qml.tape.QuantumTape() as tape:circuit.QCNN_structure(circuit.unitary.U_SO4,w,6)
    expected=[]
    layers=[([(0,7),(0,1),(2,3),(4,5),(6,7),(1,2),(3,4),(5,6)],[(1,0),(3,2),(5,4),(7,6)]),
            ([(0,6),(0,2),(4,6),(2,4)],[(2,0),(6,4)]), ([(0,4)],[(0,4)])]
    for layer,(conv,pool) in enumerate(layers):
        for a,b in conv:
            for step in range(3):
                expected.extend([('RY',(a,),[w[6*layer+2*step]]),('RY',(b,),[w[6*layer+2*step+1]])])
                if step<2:expected.append(('CNOT',(a,b),[]))
        for a,b in pool:expected.extend([('CRZ',(a,b),[w[18+2*layer]]),('PauliX',(a,),[]),('CRX',(a,b),[w[19+2*layer]])])
    actual=[(o.name,tuple(o.wires),list(o.parameters)) for o in tape.operations]
    assert actual==expected and len(actual)==125

def test_probabilities_gradient_checkpoint_and_one_step(tmp_path):
    torch.set_num_threads(1);torch.set_default_dtype(torch.float64);torch.manual_seed(17)
    model=QCNN();assert sum(p.numel() for p in model.parameters())==24
    x=torch.rand(2,256);x=x/x.norm(dim=1,keepdim=True);y=torch.tensor([0,1])
    p=model(x);assert p.shape==(2,2) and (p>=0).all()
    torch.testing.assert_close(p.sum(1),torch.ones(2));torch.testing.assert_close(p,torch.cat([model(z[None]) for z in x]))
    assert torch.autograd.gradcheck(lambda w:model.circuit(x,w),(model.params,),atol=1e-5)
    before=model.params.detach().clone();opt=torch.optim.Adam(model.parameters(),lr=.01)
    l=loss(p,y);l.backward();assert torch.isfinite(model.params.grad).all() and model.params.grad.norm()>0;opt.step()
    assert not torch.equal(before,model.params)
    torch.save(model.state_dict(),tmp_path/'checkpoint.pt');restored=QCNN();restored.load_state_dict(torch.load(tmp_path/'checkpoint.pt',weights_only=True));torch.testing.assert_close(model(x),restored(x))
    cnn=CNN().double();assert sum(p.numel() for p in cnn.parameters())==594
    assert cnn(x).shape==(2,2)
