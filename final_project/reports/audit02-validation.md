# QD-AUDIT-02 驗收

基準727dc4f；讀取independent-audit.md後進行。原18組runs、資料、模型／電路均不改。

## 收斂

新增train --convergence與convergence.py。固定n100/100epochs、原Adam .01 batch32、原初始化與shuffle。不同輸出convergence_runs，拒絕覆寫。前20epochs逐次核對原train NLL、validation NLL/accuracy（rtol1e-9 atol1e-10），不符保存mismatch.json並停止；子集ID與設定也檢查。guard測試確認差異會拒絕。未執行正式六組或20epoch重播，所以不宣稱已證明數值重現。無test讀取。

## Demo

選raster方案：Gradio沒有直接提供vector stroke列表；自訂前端不符合簡潔範圍。筆刷半徑8→2，保留原幾何／插值／L2，不使用未驗證筆寬標準化。這只改善操作細度，不保證辨識提升。細線縮圖與原向量一像素筆寬仍有差異。空白、clear、Apple/Star合成幾何、16×16與L2正規化及固定模型推論已驗證；沒有使用test或硬編碼輸出。原向量渲染逐像素一致性已於audit01的20張training圖驗證，本輪不冒稱raster也逐像素一致。

## 獨立安裝

從GitHub clone至 /Users/nccuphysics/computation/quantum-quick-draw-clean，Python3.11新venv（無system-site-packages），pip install -r requirements.txt成功。本輪候選修改複製到clone驗證，沒有引用舊專案Python package／資料。5 passed、1 skipped（無smoke artifacts）、1 deselected（禁止訓練step），20.25秒。資料val與固定CNN/QCNN checkpoint載入及推論正常。

已在隔離環境啟動Gradio並檢查HTTP200；直接呼叫同一介面callbacks驗證空白、clear、Apple與Star合成圖及輸入預覽。非人工滑鼠逐筆驗收。README已重寫，舊版完整保留docs/README-before-audit02.md及git歷史。六組正式計算需使用者執行，未產生任何收斂結論。
