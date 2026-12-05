# 通道state重參數化，再做block dyadic skip

此階段的目標仍是完整IJB-C TAR>96%@FAR1e-4、nonfinite來源<50，且每block一次1D
cyclic64 DW、兩個共用dyadic skip scalars、skip/DW/PW1/PW2 scale bits3/17/6/2，共28bits。
目前最佳既有checkpoint為95.7867%，本階段尚無新TAR，不把數學等價測試當成辨識率成果。

## 先保留原本current skip的通道差異

原block輸入`m_i=s0_i*x_i+s1_i*x_(i-1)`。使用正的固定通道尺度`R_i`，令
`x_i'=R_i*x_i`、`R_0=1`。轉換後的兩套vector skips為：

```
s0_i' = R_(i+1) * s0_i / R_i
s1_i' = R_(i+1) * s1_i / R_(i-1)
```

若選`R_(i+1)=a_i*R_i/s0_i`，其中a_i是shared dyadic，s0_i'就恰好等於a_i。
這先吸收主要current skip的channel差異，再近似previous skip。實際會限制R的範圍，
被clamp的通道不再滿足上述current精確等式，因此兩個scalars都會用MS1M訓練圖重新擬合。
不宣稱任意原checkpoint換成兩個scalars後完全等價。

對原有`u=DW(m)+b_D; g=PW1(u)+b_1; y=m+PW2(u*g)+b_2`，令u'=R*u、g'=g/R：

```
DW weight 不變，DW bias *= R
PW1 weight = diag(1/R) * PW1 weight * diag(1/R)，PW1 bias /= R
PW2 weight = diag(R) * PW2 weight，PW2 bias *= R
```

乘積u'*g'=u*g不變。這些變換離線摺入原有BN/PW參數，head原有BN亦摺入R_last的逆變換，
最後embedding保持原座標。保留vector skips時是浮點數學等價；實際FP32仍量測rounding差異。
原生degree2 bilinear product不變，沒有新activation approximation target或interval。

部署模型仍是一般`DyadicSkipQATNet`，R沒有新增到encrypted forward，也沒有新增PT masks、
DW呼叫、層數或額外rescale。R只是訓練metadata；實際效果已在原有weights／BN buffers中。

## 初始化與恢復

`initialize_state_gauge.py`先將來源轉為權重量化關閉的vector cyclic model，計算R，再檢查
vector-gauge整網embedding及每層state的等價性。每block兩個scalars以64張seeded MS1M圖做
2×2 regularized LS、dyadic grid搜尋，另64張訓練圖作holdout；不用IJB-C影像或身分標籤。
另在LS解附近用完整block NMSE選候選，記錄heldout u／g／product與residual-state ranges。

輸出`student_initialized.pt`是shared dyadic模型，`student_vector_anchor.pt`是僅供訓練的
exact vector-gauge anchor；metadata保存`state_equalization.gains`。FP恢復可在anchor與共享
scalar間漸變，再以standalone student驗證。Teacher feature targets在loss中乘同一份R，
避免用不同座標強制匹配。Feature loss與校準NMSE會將prediction及target同除R，
維持原teacher座標的誤差權重；不能因為換座標就偏重R較大的channels。Inference不做這一步。

## Optimizer與後續QAT

非均勻R會使部分BN affine與PW1參數很小，不能直接用共用LR更新materialized tensors。
`StateGaugeAdamW`對被縮放的參數保留canonical shadow masters，以anchored affine map
回填原模型：`theta'=theta'_init+C*(theta-theta_init)`。這避免每步除R再乘R的round-trip漂移，
也使zero-LR step保持模型不變。原有DW/PW uniform equalization的LR／eps／decay仍組合使用。

Gradient clipping在原座標以FP64累積norm，再建立shadow gradients。若gradient非有限，
保持模型與optimizer moments不更新，沿用原有同步skip／停止上限。Shadow masters只存在
optimizer與last.pt；不進入inference state_dict。教師targets的R與skip anchors的R必須吻合。

後續DW/PW量化座標搜尋同樣使用gauge後teacher states，保留R metadata；部署仍使用正式
3/17/6/2精度，無extra bits。最後逐項CUDA整數驗證與完整IJB-C，方能判定是否達標。

R可能改變內部訊號尺度與權重量化敏感度，因此會比較受限gain範圍並記錄calibration／
holdout ranges。這些是抽樣診斷，不是全域range或實際CKKS rescale/BTS的精度保證。

## 輕量驗證

121項focused tests通過，包括任意vector gauge的整網／每層FP64等價、當transformed previous
skip共用時普通兩scalar模型也精確等價、bounded gains、QAT等價誤用拒絕、shadow AdamW
與canonical更新一致、zero-LR不漂移、uniform equalization組合、feature loss座標不變及nonfinite-gradient skip。
完整訓練／校準與IJB-C只在Slurm H200 compute nodes執行。

完整恢復的Slurm wrapper先用`audit_state_gauge_smoke.py`檢查真實2-step checkpoint與last.pt：
同一份R、同一個backbone schema、兩個shared scalar、參數及shadow masters有限、原stem與
gauged BN buffers不變，且確實已有參數更新。Smoke的standalone scalar模型尚未恢復，
這裡不拿未完成的辨識率當成integration是否通過的門檻。若檢查失敗，完整訓練不啟動。

首輪975263／975264已完成兩種gain bounds的GPU初始化診斷。純vector gauge的FP32
embedding最大差分別1.69e-5／1.54e-5，teacher residual-state holdout峰值15.72／12.03；
但直接scalar fit仍有48/128張訓練校準／holdout圖無效，尚無辨識率成果。
此首輪NMSE使用gauged coordinates，舊輸出保留。改用原teacher誤差座標重新擬合的
975320／975321已完成，輸出為`state_gauge64_init3_002`／`state_gauge8_init3_002`。
兩組128張訓練校準／holdout圖仍分別有105／90張無效，不能作已恢復的模型；
必須經由vector anchor homotopy及完整FP恢復／QAT驗證。這些數字不是IJB-C結果。

最初的2-step smoke（975375／975377）在參數檢查時失敗，原因是總步數2小於
skip transition的1000步，沒有任何訓練更新；其下游975450–975455由Slurm因依賴失敗
自動取消。已加入`--smoke-updates 2`，保留正式6000步的mix／skip／LR排程並在第2步
儲存及結束，status明確標示`smoke_only`，不宣稱完成恢復。正式stage wrapper拒絕此選項。

2026-12-05 UTC重新提交：

|gain上限|2-step smoke|FP恢復6000步|QAT5000步|條件式FC alignment|
|---|---|---|---|---|
|8|975499|975501|975502|975503|
|64|975500|975504|975505|975506|

每列依序`afterok`；FP恢復還須通過真實smoke checkpoint invariants檢查。
FP與QAT均附完整IJB-C，QAT另含CUDA整數驗證。若QAT已達標，FC alignment自動略過。
每列最多一個8GPU job，兩列合計最多16GPU。提交時smoke仍在等待資源，尚無本階段新TAR。
目前狀態及驗證成績以`validation/block_dyadic_skip_latest.json`為準。
