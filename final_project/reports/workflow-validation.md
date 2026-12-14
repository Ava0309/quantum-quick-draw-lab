# 最終版必要功能驗證

基準：354e53cdb6a4e5d591b06c2efb69a84195ee7179。持久工作副本 `/Users/nccuphysics/computation/quantum-quick-draw-final`，從 GitHub clone。

## 真實資料 smoke

每模型僅一次、seed17、一個 epoch；各類一張 training 與 validation，獨立 smoke_runs 目錄。未讀 test，未修改模型或切分。

|模型|Training NLL|Validation NLL|Validation accuracy|
|---|---:|---:|---:|
|CNN|0.6942211649939107|0.6924082628745257|0.5|
|QCNN|0.8134174323372523|0.6148179248367286|1.0|

這些僅是兩張驗證圖的流程檢查，不能比較模型效能。checkpoint 已存檔並重載。Smoke 權重與結果不納入 GitHub 正式實驗。

## 範圍

無正式訓練、無 test scoring。原始模型與電路檔案未修改。新增 test 評估只提供入口。Demo 拒絕 smoke checkpoint，正式模型尚不存在時顯示缺少模型。
