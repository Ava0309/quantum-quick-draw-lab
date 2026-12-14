# 獨立科學審查 QD-AUDIT-01

## Executive summary

基準 4f1667308ff81f3f3eebc420a8179fc84574d6a9。獨立重算既存預測，不訓練、不重選 checkpoint。沒有在已核對部分發現 P0 評估錯誤；這不是對未測部分的正確性保證。研究可作「固定預算下的公開 QCNN 電路遷移比較」，不可作量子優勢、最佳模型或完整論文數值重現。最重要限制為歷史 test 暴露、僅三 seeds、未充分收斂與 raster/vector domain shift。

## A 研究設計

Apple/Star 的圓滑外輪廓與角點差異適合教學二分類，但不能推廣至 Quick Draw 全類別。沒有證據表明此二類是無偏隨機選擇，應揭露任務選擇。25/100/200 是 CPU 預算與學習曲線的工程取捨，不是功效分析導出的最佳樣本數。data.py 固定 seed 下前綴抽樣，25⊂100⊂200；seed 同時影響子集、初始化與 batch 次序，因此三次變異不是純初始化變異，也不是母體信賴區間。validation/test 各類100的固定分割不可由三 seeds 當作三個獨立測試集。

資料身份沿用既有分割；前次 final02 已驗證匯出圖逐元素一致及 ID 隔離，本次未改資料。相同 ID 隔離不能排除不同 ID 的近似畫作；原建置器另以 stroke geometry hash 去除完全相同幾何。歷史 test 曾被觀察，即使此次固定 checkpoint 評估合法，也無法消除整個研究歷程的選擇偏差。

## B 物理、原碼與矩陣

來源：[原論文 III.3、Fig.1](https://arxiv.org/html/2108.00661)、[作者 unitary.py](https://raw.githubusercontent.com/takh04/QCNN/main/QCNN/unitary.py)，固定來源版本見 SOURCE.json。論文比較 bilinear interpolation、PCA、autoencoder；amplitude encoding 配 bilinear，其餘編碼有 PCA/autoencoder。故本專案向量 rasterization＋LANCZOS 不是原論文的前處理重現。8 qubits 為其示例／模擬架構，不是經證明最優解析度。

Amplitude state 為 |ψ⟩=Σx_j|j⟩、Σx_j²=1；16²=256=2⁸。列優先排列映射至8位元基底，量子線最近鄰不等於2D像素最近鄰，不具已證明的影像平移等變性。

定義 RY(t)=[[c,-s],[s,c]]、RX(t)=[[c,-is],[-is,c]]、RZ(t)=diag(exp(-it/2),exp(it/2))，c=cos(t/2)、s=sin(t/2)。X=[[0,1],[1,0]]，CX=P0⊗I+P1⊗X，CR=P0⊗I+P1⊗R。以右方先作用：U=(RY4⊗RY5)CX(RY2⊗RY3)CX(RY0⊗RY1)。這是原碼 U_SO4 的實數正交、det=+1 電路；名稱不能替代對完整 SO(4) 覆蓋性的證明，本審查不額外宣稱其全域可達性。

circuit.py 七個函式與 vendor 原碼 AST 比對；test_final.py 逐 gate/wire/索引核對125項。配對依序：第一層 (0,7),(0,1),(2,3),(4,5),(6,7),(1,2),(3,4),(5,6)，第二層 (0,6),(0,2),(4,6),(2,4)，第三層 (0,4)。每尺度共享6參數；pooling 共享2參數。保留 [0,2,4,6]→[0,4]→[4]。原有 reports/circuit.txt 與 block 圖是同一程式所繪；圖中角度僅示意，不能當作已訓練 checkpoint。

Pooling 順序 CRZ(a)、X(control)、CRX(b)。若 ρij=⟨i|ρ|j⟩（control分塊），保留子系統 E(ρ)=RX(b)ρ00 RX†+RZ(a)ρ11 RZ†。控制位不再使用的部分追蹤使跨分支 coherence 消失；並非 max pooling 或真的把 simulator 縮小成一 qubit。default.qubit 仍維持8線純態。最後 p_y=Tr[(|y⟩⟨y|_4⊗I)ρ]，Apple=0、Star=1。

**有效參數的重要修正**：最後 pooling 的 a=params[22] 不影響讀出，因 RZ†|y⟩⟨y|RZ=|y⟩⟨y|，另一分支的 RX 不會與其干涉。因此名義24、有效可辨識維度至多23；這不是恰有23個獨立有效參數的證明。其他特殊初始化、資料分布或參數點可降低 Jacobian rank。保持原碼不刪參數。

13 SO4 blocks各8 gates、7 pooling各3 gates，共125：78 RY、26 CNOT、7 CRZ、7 X、7 CRX。不含 state preparation、measurement 或硬體分解；不能稱125個硬體基本閘總成本。

## C 訓練與公平性

models.py CNN 為兩層4/8通道、平均池化與二分類線性層，是簡單合理 baseline，不是原論文CNN完全復刻，也未代表最佳經典方法。兩模型接收同一16×16 L2陣列，QCNN直接Born機率，CNN softmax。CNN參數40+296+258=594，QCNN24，比例24.75倍；不代表24.75倍加速。單一complex128 statevector僅4KiB，但autograd、batch及state preparation的時間／記憶體另計。

train.py：Adam .01、batch32、20epochs、平均clamped NLL、validation最低NLL存檔。QCNN標準常態、CNN PyTorch預設初始化不同且合理但未做初始化公平性研究。原 Training.py Nesterov、batch25、200updates，不能稱訓練配方重現。各資料量實際40/140/260updates；相同epochs公平的是資料遍歷數，不是運算預算或收斂程度。不能從此分離資料量與更新次數效應。

詳見 audit/convergence.csv。QCNN n200 seed43 train NLL 0.68228→0.49193、val 0.65716→0.50054，最佳epoch20。這不支持「已過擬合造成下降」；低NLL與accuracy下降可以並存，因前者使用全部置信度、後者有0.5門檻。局部極值、分類偏置、未收斂均是假說，不能由test診斷後調參。先用validation分析，必要時另經批准固定延長所有QCNN配置同等預算，不只挑最差seed。

## D 數值重算

audit/recomputed.csv：36份逐筆預測獨立重算 accuracy、NLL、confusion matrix；與原存檔全部一致，機率非負且和為1。audit/statistics.json 提供各模型／資料量／split三seeds平均及ddof=1樣本標準差。audit/convergence.csv 提供原始history摘要。沒有覆寫原結果。重算公式：accuracy=mean(argmax p=y)，NLL=−mean log(max(p_y,1e−12))；標準差 sqrt(Σ(x−mean)²/(3−1))。這是保存機率的一致性審查，不是重新執行18組推論，也不能證明所有訓練記錄不可偽造。

## E 解析度及 Demo

audit/apple-resolution.png、star-resolution.png 各10張，取既有training每類前10個ID，未依模型表現挑圖；是可追溯展示樣本，不宣稱統計代表性。selected-training-ids.json 保存完整ID。四欄依序為重建原灰階、實際L2輸入、32與64灰階。重建16×16再L2與既存陣列20張全部相符。

原render：vector點bbox中心、長邊跨度映射12像素，64×64畫布寬4畫線，LANCZOS降16，黑底白筆，除255後L2。32/64比較固定幾何視野及相對筆寬（不是直接呼叫size改參數造成不同留白）；只繪圖不作新資料集。可見星形交叉洞合併、尖角鈍化，Apple葉片與果梗細節變弱；主要圓輪廓與星角仍可辨。不能以20張保證所有筆畫未消失。L2只整體縮放，不會新增幾何資訊，圖中較暗是統一色階的結果。

16×16足以支持「這個解析度下二分類」：既有validation已有明顯高於chance的辨識；不等於最佳解析度或無資訊損失。32²需10qubits、64²需12qubits，statevector分別16/64KiB，是8qubits的4/16倍；每gate時間大致同倍，總成本還受gate數及反傳影響。原8→4→2→1不能原封不動套10/12qubits；升解析度需另設計/降維，不屬本輪。

Demo raster bbox包括筆畫厚度，vector bbox為中心線；BICUBIC affine＋LANCZOS比原流程多一次插值。原auto brush半徑約256/50≈5px，典型192px畫作縮至12px後筆寬約0.625px；改明示半徑8px，對192px長邊約1px。這是尺度匹配工程近似，非驗證最優；過小畫作仍會變粗。介面宜畫接近畫布主要區域。空composite原會產生錯誤，已加空值防護。沒有針對Apple/Star硬編碼機率。

## F 問題清單及處置

|等級|問題、證據／原因|影響與修正|重訓？|驗證|
|---|---|---|---|---|
|P0|已核對範圍未發現錯誤評估／身份洩漏|不等於全部PASS|否|36檔重算|
|P1|24名義誤作24有效；最後RZ與測量對易|補充≤23推導，保留原電路|否|解析推導|
|P1|20epoch最佳常在末端；固定epoch混合資料量與updates|限縮結論，不宣稱收斂／最佳能力|僅建議另案|history表|
|P1|歷史test暴露、三seed及類別選擇|報告揭露，不能聲稱全新盲測或顯著量子優勢|否|研究紀錄|
|P1|Demo筆寬與bbox域差異|明示半徑8及使用限制；無法完全消除raster/vector差異|否|前處理測試；人工全流程仍待完成|
|P1|清空composite=None未防護|已修正為空白提示|否|新增空值測試|
|P2|README混有早期「未訓練／沒有test評分」狀態|新增權威目前狀態與本報告連結；舊歷史敘述須按日期閱讀|否|文件diff|
|P2|重現腳本需要本機raw vectors|明示外部原始向量路徑；不影響GitHub模型推論|否|20張精確匹配|
|P2|依賴版本範圍、未從零安裝|已用現有Python3.11驗證，乾淨環境仍未驗證|否|不冒稱已完成|
|P3|解析度訓練比較／更多seeds|非期末必要；不執行|需另案|先固定train/val方案|

## G 修改、驗收及可宣稱範圍

git保留完整前版。安全修改僅Demo空值處理／明示筆寬、文件與新增audit產物。models.py、circuit.py、data及18組runs均不修改。原作者署名、Apache-2.0與資料CC BY4.0保持。主要用途：data.py讀資料；models.py模型；circuit.py原碼配對；train.py訓練；evaluate_test.py固定checkpoint評估；demo.py展示；summarize.py既存結果圖表；vendor來源存檔。

可宣稱：固定資料分割、固定預算下，兩模型能執行Apple/Star分類；QCNN名義參數更少；原指定gate結構保留；16×16有可用分類訊息。不能宣稱：量子優勢、模擬器加速、普遍少樣本優越性、充分收斂、最佳解析度、無洩漏全新盲測或24個獨立有效參數。

Demo驗收：既有final02已完成localhost啟動與API推論；本輪核對前處理、checkpoint保護及程式gate測試，不將先前API測試冒充本輪人工手繪。空白、清除callback結構已檢查；完整人工滑鼠繪圖／清除／推論流程仍未驗收，建議上台前操作一次。不能宣稱完全通過現場驗收。

不建議為期末立即追加正式訓練。若教授要求收斂比較，先另案批准固定延長預算，僅train/validation，所有對照同等規則，不根據test再選模型。若要求解析度效果，先做CNN16/32固定train/validation；量子模型提升解析度會改變架構，應另研究，不混入本次重現。

### 本輪實際測試補充

5 passed、1 deselected（排除會做訓練step的舊測試），1.54秒。另實際建立Gradio Blocks並直接呼叫其callbacks：空composite回提示、clear回白底與空輸出、固定正式checkpoint完成合成L形筆畫推論、預覽shape16×16、兩機率各和為1。594/24以程式重新計數。這些是callback驗證，仍不是人工瀏覽器繪畫驗收。git diff確認模型、資料與runs無變更。
