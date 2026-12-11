# 最終版：Hur et al. QCNN × Quick Draw Apple／Star

本版是公開電路重現與資料集遷移，不是新量子電路研究。所有舊程式、資料、checkpoint與歷史結果保留，最終版位於獨立 `final_project/`。

## 來源與直接沿用範圍

- 論文：https://arxiv.org/abs/2108.00661 ，Tak Hur、Leeseok Kim、Daniel K. Park，2022。
- 原碼：https://github.com/takh04/QCNN ，commit `9091189e198cb9d50c5e938b224a17bcfb2c14f9`。
- Apache-2.0全文：`vendor/LICENSE.md`；署名與修改紀錄：`NOTICE.md`；版本與SHA256：`SOURCE.json`。

`U_SO4`、`Pooling_ansatz1`直接呼叫未修改的原始unitary.py。`circuit.py`原樣抽出三層convolution、三層pooling及QCNN_structure，只有import改為相對路徑。保留原始Training.py作為訓練方法比較依據，不執行它的舊版資料／模型依賴。

## 電路與數學

8 qubits、16×16影像row-major展平，使用既有L2正規資料：

\[
|\psi(x)\rangle=\sum_{j=0}^{255}x_j|j\rangle,\quad\sum_j x_j^2=1.
\]

每層共享6個SO4參數。按照時間順序，其pair(a,b)是：

```
a: ─RY(p0)─●─RY(p2)─●─RY(p4)─
b: ─RY(p1)─X─RY(p3)─X─RY(p5)─
```

\[
R_Y(t)=\begin{pmatrix}\cos(t/2)&-\sin(t/2)\\\sin(t/2)&\cos(t/2)\end{pmatrix},\quad
U=(RY(p4)\otimes RY(p5))CX(RY(p2)\otimes RY(p3))CX(RY(p0)\otimes RY(p1)).
\]

pooling pair(control,keep)的時間順序為CRZ(q0)、X(control)、CRX(q1)，完全保留原作者設計，沒有移除或補上最後的X。

```
control: ─●────X────●──── (不再操作)
keep:    ─RZ(q0)───RX(q1)─
```

其中 RX(t)=cos(t/2)I−i sin(t/2)X，RZ(t)=diag(e^(-it/2),e^(it/2))；controlled R=P0⊗I+P1⊗R。控制原為0的分支在X後受RX作用；原為1的分支先受RZ，再翻轉控制位元。丟棄control的等效通道為：

\[
\mathcal E(\rho)=RX(q1)\langle0|\rho|0\rangle RX(q1)^\dagger
+RZ(q0)\langle1|\rho|1\rangle RZ(q0)^\dagger.
\]

這是條件式資訊壓縮，不是classical max pooling。模擬器保留所有8 wires，但最後只取wire4的marginal，等效忘記其他wires。

|層|Convolution pairs（依序）|Pooling pairs（control,keep）|保留wires|
|---|---|---|---|
|1|(0,7),(0,1),(2,3),(4,5),(6,7),(1,2),(3,4),(5,6)|(1,0),(3,2),(5,4),(7,6)|0,2,4,6|
|2|(0,6),(0,2),(4,6),(2,4)|(2,0),(6,4)|0,4|
|3|(0,4)|(0,4)|4|

參數切片：卷積[0:6]、[6:12]、[12:18]；pooling[18:20]、[20:22]、[22:24]，總24個。13個SO4 blocks及7個pooling blocks，共125個gate operations（RY78、CNOT26、CRZ7、X7、CRX7），不含encoding及measurement。

最後Born rule：p(y)=Tr[(|y⟩⟨y|_4⊗I)ρ]，`qml.probs(wires=4)`輸出[p0,p1]；Apple=0、Star=1。不再加softmax或新的readout gate。

實際PennyLane產生的完整電路圖：`reports/circuit.txt`；block圖：`reports/U_SO4.txt`、`reports/Pooling_ansatz1.txt`。圖中數字僅為展示角度，不是訓練成果。

## 本專案修改與差異

|項目|論文／指定原始碼|本專案|
|---|---|---|
|資料|論文研究MNIST/Fashion-MNIST等設定|既有Quick Draw Apple、Star完整圖|
|電路|SO4＋Pooling_ansatz1三層|完全保留指定gate/wires/共享/順序|
|介面|PennyLane NumPy／Autograd|Torch nn.Module、default.qubit、CPU float64、解析backprop、batch broadcasting|
|初始化|Training.py使用24維標準常態|Torch標準常態；分布一致，RNG序列不相同；固定seed|
|Optimizer|Training.py：NesterovMomentumOptimizer，lr=.01|沿用本專案Torch Adam，lr=.01；並非相同optimizer重現|
|Loss|Training.py：batch總和cross entropy|平均NLL，數學上為原binary loss除以batch大小，另加1e-12數值下限|
|Budget|Training.py：200 updates、batch25、有放回抽樣|20epochs、batch32、每epoch shuffle無放回；每類25/100/200分別40/140/260 updates|
|選模|指定Training.py回傳最後參數|依validation NLL保存最佳epoch|

原論文比較多種訓練設定，表內optimizer/budget等精確數字指本次保存的Training.py，不宣稱它代表整篇論文所有實驗。此版保真的是指定電路；資料、訓練工具及預算差異必須在期末報告揭露。

CNN沿用舊有4、8 channels與兩次average pooling，僅把Linear(128,4)改為Linear(128,2)，參數594個。DNN本輪不新增。

## 資料隔離

只載入既有 `data/formal/train.npz` 與 `val.npz`，篩選原標籤0(apple)、2(star)，並將star映射為1，取完成度索引-1。依既有原畫身份保留split，沒有重新render或下載。每個seed依類別打亂後取前N，形成25⊂100⊂200巢狀子集。validation每類100張。

本版loader拒絕test；未提供自動測試集評估，以免在訓練完成前使用它。既有test身份仍保留不動，且它曾用於歷史研究，不能稱為全新未見資料。後續若需要最終test評估，應另行明確決定，現在的evaluate只做validation。

## 驗證與執行

必要測試核對：複製函式AST完全相同；逐gate名稱、wire、參數索引共125項完全符合原順序；24參數、二機率、batch/serial一致、autograd與有限差分、checkpoint roundtrip。僅一次smoke：seed17、兩張合成輸入、一個Adam step。沒有讀真實資料或test，沒有正式訓練。記錄：`reports/tests.txt`。

本機單一run（本次未執行）：

```bash
cd quantum-quick-draw-lab
.venv/bin/python -m final_project.train --model qcnn --n 25 --seed 17 --epochs 20
```

完整預定範圍共18runs：2模型×3資料量×3seeds；非調參搜尋，請在決定執行時才使用：

```bash
cd quantum-quick-draw-lab
for model in qcnn cnn; do
  for n in 25 100 200; do
    for seed in 17 29 43; do
      .venv/bin/python -m final_project.train --model "$model" --n "$n" --seed "$seed" --epochs 20
done; done; done
```

輸出至final_project/runs/；保存config、資料hash/IDs、逐epoch紀錄、best.pt及validation逐張機率。為簡化不提供epoch續跑；已存在目錄會拒絕覆蓋。這組budget是明示的操作設定，不是已最佳化配方。訓練CLI已提供但未做真實資料端到端執行。本輪不開發展示介面。

## 安裝

Python 3.11；於 repository 根目錄執行：
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
資料已隨 repository 附上，無需上層專案。test 僅封存；現有評估入口只評估 validation。
