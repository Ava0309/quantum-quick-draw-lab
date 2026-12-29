# 1. 載入套件
from pathlib import Path
from datetime import datetime
import json
import hashlib
import numpy as np
import torch
from torch import nn
import pennylane as qml

# 2. 設定實驗參數
MODEL = "qcnn"
N_PER_CLASS = 100
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.01
SEED = 17
RUN_TEST = False
# 測試只使用已固定的展示權重，不用測試資料選擇 epoch。
ROOT = Path(__file__).resolve().parent

# 3. 讀取資料集
def load_data(split, n=None, seed=17):
    if split not in ("train", "val", "test"):
        raise ValueError("未知的資料切分")
    with np.load(ROOT / "data" / f"{split}.npz") as data:
        indices = np.flatnonzero(np.isin(data["y"], [0, 2]))
        if n is not None:
            rng = np.random.default_rng(seed)
            indices = np.concatenate([
                rng.permutation(indices[data["y"][indices] == label])[:n]
                for label in (0, 2)
            ])
        # -1 是最後完成度，保留原本的16×16完整圖。
        images = torch.tensor(data["x"][indices, -1], dtype=torch.float64)
        labels = torch.tensor((data["y"][indices] == 2).astype("int64"))
        sample_ids = data["key_id"][indices].copy()
    return images, labels, sample_ids

# 4. 建立傳統 CNN
class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Conv2d(4, 8, 3, padding=1),
            nn.ReLU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(128, 2),
        )

    def forward(self, images):
        return self.net(images.reshape(-1, 1, 16, 16)).softmax(-1)

# 5. 定義量子卷積單元 U_SO4
# 沿用 Hur 等人的閘順序與控制方向。
def U_SO4(params, wires):
    qml.RY(params[0], wires=wires[0])
    qml.RY(params[1], wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.RY(params[2], wires=wires[0])
    qml.RY(params[3], wires=wires[1])
    qml.CNOT(wires=[wires[0], wires[1]])
    qml.RY(params[4], wires=wires[0])
    qml.RY(params[5], wires=wires[1])

# 6. 定義量子池化單元 Pooling_ansatz1
# 沿用 Hur 等人的閘順序與控制方向。
def Pooling_ansatz1(params, wires):
    qml.CRZ(params[0], wires=[wires[0], wires[1]])
    qml.PauliX(wires=wires[0])
    qml.CRX(params[1], wires=[wires[0], wires[1]])

# 7. 建立完整 QCNN 電路
# 每一尺度共享參數，最後只讀出 wire 4。
def conv_layer1(U, params):
    U(params, wires=[0, 7])
    for i in range(0, 8, 2):
        U(params, wires=[i, i + 1])
    for i in range(1, 7, 2):
        U(params, wires=[i, i + 1])

def conv_layer2(U, params):
    U(params, wires=[0, 6])
    U(params, wires=[0, 2])
    U(params, wires=[4, 6])
    U(params, wires=[2, 4])

def conv_layer3(U, params):
    U(params, wires=[0, 4])

def pooling_layer1(V, params):
    for i in range(0, 8, 2):
        V(params, wires=[i + 1, i])

def pooling_layer2(V, params):
    V(params, wires=[2, 0])
    V(params, wires=[6, 4])

def pooling_layer3(V, params):
    V(params, wires=[0, 4])

def QCNN_structure(U, params, U_params):
    # 前18個參數分給三層卷積，後6個分給三層池化。
    param1 = params[0:U_params]
    param2 = params[U_params:2 * U_params]
    param3 = params[2 * U_params:3 * U_params]
    param4 = params[3 * U_params:3 * U_params + 2]
    param5 = params[3 * U_params + 2:3 * U_params + 4]
    param6 = params[3 * U_params + 4:3 * U_params + 6]
    conv_layer1(U, param1)
    pooling_layer1(Pooling_ansatz1, param4)
    conv_layer2(U, param2)
    pooling_layer2(Pooling_ansatz1, param5)
    conv_layer3(U, param3)
    pooling_layer3(Pooling_ansatz1, param6)

class QCNN(nn.Module):

    def __init__(self):
        super().__init__()
        # 各像素振幅已滿足平方和為1，不再次改變輸入。
        self.params = nn.Parameter(torch.randn(24, dtype=torch.float64))

        @qml.qnode(qml.device('default.qubit', wires=8), interface='torch', diff_method='backprop')
        def circuit(x, params):
            qml.AmplitudeEmbedding(x, wires=range(8), normalize=False)
            QCNN_structure(U_SO4, params, 6)
            return qml.probs(wires=4)
        self.circuit = circuit

    def forward(self, x):
        return self.circuit(x.reshape(-1, 256), self.params)

# 8. 定義損失函數
def loss(probabilities, labels):
    # 平均負對數似然；下限避免 log(0)。
    log_probabilities = probabilities.clamp_min(1e-12).log()
    return -log_probabilities[torch.arange(len(labels)), labels].mean()

# 9. 模型評估函式
def evaluate(model, images, labels):
    with torch.no_grad():
        probabilities = torch.cat([model(batch) for batch in images.split(32)])
    metrics = {
        "nll": loss(probabilities, labels).item(),
        "accuracy": (probabilities.argmax(1) == labels).double().mean().item(),
    }
    return metrics, probabilities

# 10. 模型訓練
def train_model():
    if MODEL not in ("cnn", "qcnn"):
        raise ValueError("MODEL 必須為 cnn 或 qcnn")
    if N_PER_CLASS not in (25, 100, 200) or EPOCHS < 1 or BATCH_SIZE < 1:
        raise ValueError("請檢查資料量、epochs 與 batch size")
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    images, labels, ids = load_data("train", N_PER_CLASS, SEED)
    val_images, val_labels, val_ids = load_data("val")
    output = new_output("training")
    model = (QCNN() if MODEL == "qcnn" else CNN()).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    config = {
        "model": MODEL, "n": N_PER_CLASS, "seed": SEED,
        "epochs": EPOCHS, "batch": BATCH_SIZE, "lr": LEARNING_RATE,
        "optimizer": "Adam", "dtype": "float64", "training_ids": ids.tolist(),
        "torch": torch.__version__, "pennylane": qml.__version__,
        "data_sha256": {split: hashlib.sha256((ROOT / "data" / f"{split}.npz").read_bytes()).hexdigest()
                        for split in ("train", "val")},
    }
    save_json(output / "config.json", config)
    history = []
    best_nll = float("inf")
    generator = torch.Generator().manual_seed(SEED)
    for epoch in range(EPOCHS):
        total_loss = 0.0
        for indices in torch.randperm(len(images), generator=generator).split(BATCH_SIZE):
            optimizer.zero_grad()
            batch_loss = loss(model(images[indices]), labels[indices])
            batch_loss.backward()
            optimizer.step()
            total_loss += batch_loss.item() * len(indices)
        metrics, _ = evaluate(model, val_images, val_labels)
        history.append({"epoch": epoch + 1, "train_nll": total_loss / len(images), "validation": metrics})
        if metrics["nll"] < best_nll:
            best_nll = metrics["nll"]
            torch.save(model.state_dict(), output / "best.pt")
        save_json(output / "history.json", history)
        print(history[-1], flush=True)
    model.load_state_dict(torch.load(output / "best.pt", map_location="cpu", weights_only=True))
    metrics, probabilities = evaluate(model, val_images, val_labels)
    save_json(output / "validation.json", {
        "metrics": metrics, "ids": val_ids.tolist(), "labels": val_labels.tolist(),
        "probabilities": probabilities.tolist(),
    })
    print(f"結果位置：{output}")

# 11. 模型儲存及結果輸出
def new_output(kind):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = ROOT / "results" / f"{kind}-{MODEL}-n{N_PER_CLASS}-s{SEED}-{timestamp}"
    output.mkdir(parents=True, exist_ok=False)
    return output


def save_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")

# 12. 選擇性測試功能
def test_fixed_model():
    torch.set_num_threads(1)
    model = {"cnn": CNN, "qcnn": QCNN}[MODEL]().double()
    weight_path = ROOT / "weights" / f"{MODEL}.pt"
    model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True))
    model.eval()
    images, labels, ids = load_data("test")
    metrics, probabilities = evaluate(model, images, labels)
    output = new_output("test")
    save_json(output / "test.json", {
        "metrics": metrics, "ids": ids.tolist(), "labels": labels.tolist(),
        "probabilities": probabilities.tolist(),
        "checkpoint_sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest(),
    })
    print(metrics)


if __name__ == "__main__":
    if RUN_TEST:
        test_fixed_model()
    else:
        train_model()
