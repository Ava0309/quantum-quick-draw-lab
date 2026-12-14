# 六組100 epochs收斂補充實驗驗收

## 完整性與隔離

六組CNN/QCNN × 每類100張 × seeds17/29/43皆具config、100筆連續epoch history、validation逐張機率及可載入best.pt。Adam .01、batch32、同原始training IDs與train/val資料hash。沒有mismatch.json或收斂test.json。

各組前20 epochs與原20筆history完全相等，不只是通過容差：共120筆train NLL、validation NLL/accuracy核對。milestones.csv的10筆與best_epochs.csv的6筆已從history獨立重算驗證，SD使用ddof=1。保存機率的validation NLL與最低history NLL一致。

本機train.py、models.py、circuit.py、demo.py與已發布版本雜湊相同；入口僅load train/val，config僅記錄train/val hashes，validation IDs與原validation完全相同。這些支持本實驗僅使用training/validation；沒有OS級檔案存取稽核，不能證明使用者從未以其他程式讀過test。本輪沒有讀test影像、推論或選模。為確認歷史完整性，只對既有test結果檔做雜湊比對。

原18組共90檔（config/history/validation/best.pt/test.json）與GitHub基準cbed003完全一致。Demo checkpoint維持原n100 seed17，沒有更換。補充結果單獨保存，不取代正式18組。

## Validation里程碑（平均 ± 樣本SD，三seeds）

|模型|Epoch|NLL|Accuracy (%)|
|---|---:|---:|---:|
|CNN|20|0.094925 ± 0.027406|97.167 ± 0.764|
|CNN|40|0.068266 ± 0.008816|98.500 ± 0.500|
|CNN|60|0.070237 ± 0.003279|98.333 ± 0.289|
|CNN|80|0.079133 ± 0.005066|98.167 ± 0.577|
|CNN|100|0.083337 ± 0.018273|98.667 ± 0.289|
|QCNN|20|0.537996 ± 0.034079|92.500 ± 0.866|
|QCNN|40|0.511617 ± 0.032883|95.000 ± 0.500|
|QCNN|60|0.501352 ± 0.019282|95.333 ± 0.289|
|QCNN|80|0.498559 ± 0.018568|95.333 ± 0.577|
|QCNN|100|0.493185 ± 0.020160|95.667 ± 1.893|

Training NLL均值20→100：CNN 0.071047→0.007888；QCNN 0.529938→0.485492。完整train NLL樣本SD見milestones.csv。Training NLL為更新過程的batch加權平均，不是每epoch結束後整套train重評分。

最佳validation NLL epoch（seed17/29/43）：CNN 32/40/76；QCNN 98/100/100。

## 可支持的結論

QCNN延長固定配方後validation NLL降低、accuracy提升，且兩seed最佳仍在100，支持原20epochs並未充分訓練；不證明100已收斂，也不區分模型表達上限與最佳化限制。CNN平均validation NLL於40優於100，而train NLL持續下降，符合後期泛化／置信度惡化的可能性；accuracy與NLL不是同一指標，不應只挑較好者說故事。三seed不足以作普遍優劣或顯著性主張。沒有依此重選原正式或Demo模型，沒有追加訓練／調參／test評估。

來源：final_project/convergence_runs/{model}-n100-s{seed}/，milestones.csv、best_epochs.csv。驗證hash見convergence-verification.json。
