# QD-FINAL-02

18 組：CNN/QCNN × n=25/100/200 × seed=17/29/43。config、20 epochs history、validation 200張、best.pt 完整且均可重載。Training IDs 屬於原 train，validation IDs 等於原 val；train/val/test 身份隔離。獨立版完整圖與原專案對應圖逐元素相同。18 組 checkpoint 與使用者來源位元組相同。

18 組 test 已評估一次：accuracy、NLL、confusion matrix 見 test-results.csv，各 run/test.json 保存逐張機率及 checkpoint/data SHA256。未進行訓練、調參或 test 選模。Test 曾參與歷史研究，不是全新測試集。

Demo 固定 n100 seed17。Gradio 6.33.0 啟動成功，localhost API 使用自行繪製的橢圓加果梗圖完成推論；CNN Apple=0.9975605181，QCNN Apple=0.5969762174。這是連線與推論測試，不是準確率研究。16×16預覽成功回傳。未進行人工瀏覽器完整點擊驗證。首次沙箱禁止監聽 port，於允許 localhost 的環境重啟成功。

新增 workflow 測試：3 passed in 2.00s，涵蓋前處理、checkpoint 保護／重載與暫存 fixture 的 CSV／圖表輸出。未重跑訓練 smoke。測試 fixture 不是正式結果。
