"""Torch adapters, not a new quantum circuit."""
import torch
from torch import nn
import pennylane as qml
from .circuit import QCNN_structure
from .vendor.unitary import U_SO4

class QCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.params=nn.Parameter(torch.randn(24,dtype=torch.float64))
        @qml.qnode(qml.device('default.qubit',wires=8),interface='torch',diff_method='backprop')
        def circuit(x,params):
            qml.AmplitudeEmbedding(x,wires=range(8),normalize=False)
            QCNN_structure(U_SO4,params,6)
            return qml.probs(wires=4)
        self.circuit=circuit
    def forward(self,x):return self.circuit(x.reshape(-1,256),self.params)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Conv2d(1,4,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),
            nn.Conv2d(4,8,3,padding=1),nn.ReLU(),nn.AvgPool2d(2),nn.Flatten(),nn.Linear(128,2))
    def forward(self,x):return self.net(x.reshape(-1,1,16,16)).softmax(-1)

def loss(p,y):return -p.clamp_min(1e-12).log()[torch.arange(len(y)),y].mean()
