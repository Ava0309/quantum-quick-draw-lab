# Quantum Quick Draw Lab

大學生計算物理專案：沿用 Hur、Kim、Park (2022) 公開 QCNN 電路，遷移至 Quick Draw Apple／Star 完整圖二分類，與簡單 CNN 比較。不是量子優勢或新電路研究。

## 來源及模型

[論文](https://arxiv.org/abs/2108.00661)、[原作者程式](https://github.com/takh04/QCNN)。固定來源commit、SHA256與Apache-2.0聲明見 final_project/SOURCE.json、NOTICE.md、vendor/LICENSE.md。U_SO4、Pooling_ansatz1、三層配對與共享不變。本專案新增Torch介面、資料遷移、Adam訓練工具、評估與Demo；不重現原作者Nesterov訓練配方。

16×16 L2正規影像→8-qubit amplitude encoding→8→4→2→1 active wires→wire4 Born機率。QCNN有24名義參數；最後pooling的CRZ與Z測量對易，有效維度至多23，不代表恰好23。CNN有594參數。參數少不等於運算成本低或量子優勢。

數學、gate矩陣、配對、125 gate count及限制見 [審查報告](final_project/reports/independent-audit.md)，電路圖見 final_project/reports/circuit.txt。歷史README保存於 docs/README-before-audit02.md，不作目前執行指南。

## 安裝與Demo

Python 3.11、CPU，無CUDA要求。在repository根目錄：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m final_project.demo
```

開啟Terminal顯示的localhost網址。固定CNN/QCNN n100 seed17 checkpoint，不依test更換。黑筆白底，預設半徑2px，可清除，畫完按辨識；顯示真正16×16 L2輸入與兩類機率。

採原生Gradio raster介面，避免自訂vector前端。保留bbox、等比例映射12像素、置中、BICUBIC affine、LANCZOS降16及L2；不做未驗證的筆寬標準化。原vector以中心線bbox及固定1個輸出像素筆寬render；raster bbox包含厚度，且多一次插值。細筆刷是操作體驗修正，不宣稱辨識率提高。縮圖可能淡化細線；畫作應使用主要畫布區域。無test調整前處理。

## 資料與正式18組結果

Google Quick Draw，CC BY4.0，署名及來源見 data/README.md、manifest.json。沿用原身份隔離分割，各類train200、val100、test100；只需repository內資料。Apple=0、Star=1（儲存標籤2由loader映射）。

正式18組＝CNN/QCNN × 每類25/100/200 × seeds17/29/43，各20epochs、Adam .01、batch32、validation最低NLL選checkpoint。完整成果在 final_project/runs；test已評估，不需要重跑。以下訓練／評估命令對既存輸出會拒絕覆蓋：

```bash
python -m final_project.train --model cnn --n 100 --seed 17 --epochs 20
python -m final_project.evaluate_test --run final_project/runs/cnn-n100-s17
python -m final_project.summarize
```

## 獨立補充收斂實驗（六組已完成）

六組CNN/QCNN、n100、seeds17/29/43，重新同seed初始化、同shuffle、同loss，100epochs。只使用train/validation；不得與原18組混算，不取代原checkpoint或Demo。輸出 final_project/convergence_runs，既有目錄拒絕覆蓋，不支援續跑。

```bash
set -e
for model in cnn qcnn; do
  for seed in 17 29 43; do
    python -m final_project.train --model "$model" --n 100 --seed "$seed" --epochs 100 --convergence
  done
done
python -m final_project.convergence
```

前20epochs逐epoch比對原train NLL、validation NLL與accuracy；容差rtol1e-9、atol1e-10，差異保存mismatch.json並立即停止。調查環境版本、資料與RNG，不得默默放寬容差。資料ID也必須一致。100epochs產生milestones.csv（20/40/60/80/100之train NLL、validation NLL/accuracy平均與樣本SD）與best_epochs.csv。Training NLL是epoch內更新前batch加權平均，不是epoch結束時完整train重評分；不要混淆。完成前不能推論100epochs是否足夠或20epochs是否不足。

## 限制與驗證

三seeds不是三個獨立test，seed同時改變子集／初始化／shuffle；相同epochs在不同n有不同updates。Test曾被歷史版本使用，不能稱全新盲測。16×16有細節損失，QCNN未證明充分收斂，兩類不能推廣全Quick Draw。模擬器非量子硬體；沒有速度優勢主張。

```bash
python -m pytest -q final_project -k 'not one_step'
```

此指令排除舊的訓練step smoke，部分依本機smoke檔案的測試可能skip。審查用raw vector重建腳本另需原本raw資料，不是訓練／Demo依賴。最新驗收紀錄見 final_project/reports/audit02-validation.md。

六組收斂結果已由使用者執行完成，前20epochs精確重現原紀錄。見 [收斂驗收報告](final_project/reports/convergence-completion.md)；已存在輸出請勿重跑。這些補充結果不取代正式18組或Demo checkpoint。
