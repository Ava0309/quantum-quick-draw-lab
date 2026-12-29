# Quantum Quick Draw

量子運算課程期末作業：用 CNN 與 QCNN 辨識手繪 Apple／Star。輸入為16×16灰階圖，QCNN使用8 qubits；可在一般電腦CPU執行。

## 安裝與 Demo

需安裝 **Python 3.11**。下載專案後，在解壓縮的資料夾內開啟 Terminal。

**Windows（PowerShell）**
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
```

**macOS**
```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python demo.py
```

開啟 Terminal 顯示的網址，畫 Apple 或 Star，按「辨識」查看兩模型的機率及16×16輸入。按「清除畫布」重畫；結束時按 Control+C。

## 檔案與執行方式

|檔案／目錄|用途|
|---|---|
|`demo.py`|手繪辨識，使用已附上的模型|
|`main.py`|模型定義、自行訓練與選擇性測試|
|`plot.py`|重畫報告五張圖，輸出至 `figures/`|
|`data/`|既有 train／validation／test 資料|
|`weights/`|固定展示權重：每類100張、seed17、20 epochs選出的模型|
|`results/`|18組正式實驗、6組收斂實驗的彙整表，以及自行訓練結果|
|`LICENSES/`|來源、授權與資料紀錄|

重畫圖片：將上述啟動指令的 `demo.py` 改成 `plot.py`。

自行訓練：先修改 `main.py` 上方參數，再將啟動指令的 `demo.py` 改成 `main.py`。

```python
MODEL = "qcnn"       # "cnn" 或 "qcnn"
N_PER_CLASS = 100    # 25、100或200
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.01
SEED = 17
RUN_TEST = False
```

訓練紀錄、validation結果及最佳權重會存入 `results/` 的新目錄，不覆蓋展示權重。`RUN_TEST = True` 時改為評估固定展示權重，不進行訓練。

## 來源

- QCNN：[Hur、Kim、Park (2022)](https://arxiv.org/abs/2108.00661)，[原作者程式](https://github.com/takh04/QCNN)，Apache-2.0。保留原電路，加入PyTorch訓練及手繪介面；版本與修改說明見 `LICENSES/`。
- 資料：[Google Quick Draw](https://github.com/googlecreativelab/quickdraw-dataset)，Google與繪圖貢獻者，CC BY 4.0。

手繪畫布與資料集筆畫處理有差異；既有test曾用於歷史研究。本作業不主張量子優勢。
