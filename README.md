# Quantum Quick Draw

這是量子運算課程的計算物理期末作業：使用 Google Quick Draw 的 Apple／Star 完整圖案，比較傳統 CNN 與 Hur 等人的 QCNN。模型輸入為16×16灰階圖，經L2正規化後送入模型。QCNN使用8 qubits、三層卷積與池化，最後讀取wire 4的兩類機率。

## 檔案

```text
Quantum_Quick_Draw/
  main.py              資料讀取、模型、訓練與選擇性測試
  plot.py              重畫報告圖 1 至圖 5
  demo.py              手繪辨識介面
  requirements.txt
  README.md
  data/                train.npz、val.npz、test.npz
  weights/             cnn.pt、qcnn.pt（固定展示模型）
  results/             既有彙整表及日後自己的訓練結果
  LICENSES/            程式與資料授權、來源及檔案雜湊
```

使用Python 3.11，主要套件為PyTorch、PennyLane、NumPy、Pillow與Gradio。使用CPU即可。

## Windows 安裝

把資料夾放在目前Terminal所在位置後，在PowerShell執行：

```powershell
cd Quantum_Quick_Draw
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

## macOS 安裝

```bash
cd Quantum_Quick_Draw
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py
```

如果資料夾不在目前位置，先在Terminal輸入 `cd `，再拖曳本資料夾至視窗取得位置。

## 重畫報告圖片

安裝 requirements.txt 後，在專案根目錄執行：

- Windows：`.\.venv\Scripts\python.exe plot.py`
- macOS：`.venv/bin/python plot.py`

五張 PNG 會存到 `figures/`。圖 1 讀取 train.npz，圖 2、3 依 main.py 的量子閘與配對順序繪製示意圖，圖 4、5 使用 results 內的 test-results.csv 與 milestones.csv。重跑只會更新同名圖片，不會訓練模型或讀取測試集。缺少支援的中文字型時會使用英文標籤。

## 手繪辨識

開啟Terminal顯示的localhost網址。白底黑筆畫Apple或Star，選CNN、QCNN或兩者比較，畫完按「辨識」。介面顯示實際16×16模型輸入、分類及機率；按「清除畫布」重新畫。Terminal保持開啟，結束按Control+C。

兩個展示權重固定使用每類100張、seed17、20epochs實驗中validation NLL最低的checkpoint。畫布筆刷半徑2px；raster畫布與原始vector筆畫在筆寬、bbox及插值上仍有差異，手繪結果不等同資料集準確率。

## 修改參數及自行訓練

用文字編輯器修改main.py上方：

```python
MODEL = "qcnn"       # 可改為 "cnn"
N_PER_CLASS = 100    # 25、100或200
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.01
SEED = 17
RUN_TEST = False
```

macOS：

```bash
.venv/bin/python main.py
```

Windows：

```powershell
.\.venv\Scripts\python.exe main.py
```

使用Adam、平均NLL及float64。每個epoch計算validation指標，依最低validation NLL儲存best.pt。輸出至results下新的時間戳目錄，包含config.json、history.json、best.pt、validation.json，不覆蓋weights或先前結果。history.json包含訓練NLL與validation NLL／accuracy；validation.json包含每張圖的機率與ID。訓練NLL為更新過程中的batch加權平均。

若確定要評估固定展示模型，可將RUN_TEST改為True，再執行main.py。此時只載入weights內MODEL指定的模型評估test，不訓練。結果寫入獨立test目錄。不要使用test調整模型或選epoch。

## 既有結果與來源

results/test-results.csv：原18組正式實驗的test指標及confusion matrix。
results/milestones.csv與best_epochs.csv：原6組100epochs收斂實驗的training／validation彙整。這些檔案直接沿用既有結果，與自行訓練輸出分開。

CNN有594參數，QCNN有24個名義參數；最後pooling CRZ不影響Z讀出，有效維度至多23。保留原電路，不以參數數量主張量子加速。三seeds及兩個類別的結論範圍有限；既有test曾用於歷史研究，不是全新盲測。

- 論文：Tak Hur、Leeseok Kim、Daniel K. Park，Quantum convolutional neural network for classical data classification (2022)，https://arxiv.org/abs/2108.00661 。
- 原作者程式：https://github.com/takh04/QCNN ，Apache-2.0。沿用U_SO4、Pooling_ansatz1及三層配對、共享、閘順序。固定commit及SHA256見LICENSES/SOURCE.json，全文授權見LICENSES/Apache-2.0.txt。
- 本專案整併Torch介面、Apple/Star資料載入、Adam訓練及Gradio展示。原作者訓練器使用不同optimizer／預算，本版不是完整數值重現。
- Google Quick Draw：https://github.com/googlecreativelab/quickdraw-dataset ，Google與繪圖貢獻者，CC BY 4.0。資料來源及原前處理見LICENSES/DATA.md、data-manifest.json。儲存標籤Apple=0、Star=2，讀取時映射為0、1。NPZ保留完成度軸，以最後一個完成度讀完整圖。
