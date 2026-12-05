# 每個block兩個共用dyadic skip scalars

目標仍為完整IJB-C TAR≥96%@FAR1e-4、異常來源圖≤49；每個block一次1D cyclic64 DW，
skip/DW/PW1/PW2的serial scale product固定2^28。此版本改變模型函數，需要恢復訓練，
沒有將channel weights取平均後就宣稱等價。

## 模型與可驗證的精確編碼

`dyadic_skip.py`提供`DyadicSkipQATNet`：

```
a_t = round_half_away(latent_a_t * 2^b) / 2^b
b_t = round_half_away(latent_b_t * 2^b) / 2^b
m_t = a_t * current + b_t * previous
u = DW(m_t) + bias_dw
g = PW1(u) + bias_pw1
out = m_t + PW2(u * g) + bias_pw2
```

兩個scalar為`n/2^b`，不只限於單獨的2次方；所有channels共用。24blocks共48個skip參數，
原本為24576個。原有degree2 bilinear activation不變，沒有新activation或多項式近似。
所有64個spatial positions在trunk持續運作，只在head裁回7×7。

投影僅作用於明文模型參數，訓練用STE，部署不在密文資料上做round或branch。
FP DW/PW恢復階段也保持dyadic scalar硬投影。Checkpoint保存兩個continuous latent參數，
metadata另列實際inference scalars與整數numerators，讀取時嚴格核對。改變denominator precision
時，從來源的實際inference scalars初始化，避免誤用latent的小數部分。

常數slot mask的唯一非零polynomial coefficient是DC；scale2^b時，係數就是整數n。
`verify_dyadic_export`除了逐項驗證全部masks，另外檢查48個skip masks的DC numerator正確、
其他coefficients全零。這表示skip scalars額外的CKKS編碼誤差為0；從channel weights變成
scalar的結構誤差，以及DW/PW的量化誤差仍存在。

## 預算與初始化

| 實驗 | skip | DW | PW1 | PW2 | 合計 |
|---|---:|---:|---:|---:|---:|
| 低分母scalar | 4 | 16 | 6 | 2 | 28 |
| 保留前輪分配的對照 | 8 | 12 | 6 | 2 | 28 |

兩條parallel skip branches各使用同一個skip scale，serial路徑只計一次。
第一組scalar格點1/16；同一份FP恢復模型轉成1/256格點的對照初始化時，原有scalar都仍可
精確表示。DW呼叫次數、參數原有的BN/gate folding與名義scheme3 HE排程均保持。
這仍是weight-encoding QAT；真實ciphertext RNS/rescale/BTS與新constant-scalar executor
需要另外驗證，不能用nominal ledger或FP32結果代替。首輪message-rounding proxy關閉。

Teacher固定使用已達標的folded QAT模型：
`work_dirs/youwei_folded28_encoding_001/student_final.pt`，SHA256
`093eed0856e286f9270d3814088a856e7b47e65af0412f3f1f8bb580a1075f8a`，
TAR96.04745104054814%、異常來源11。保留該baseline。

`initialize_dyadic_skip.py`使用64張seeded MS1M訓練影像，另64張訓練影像為holdout；
從teacher states擬合兩個shared coefficients，以原channel平均值為ridge prior做2×2 least
squares，再在附近dyadic integer grid搜尋。每層都量測residual input NMSE及完整block NMSE，
並記錄整網embedding的finite counts與teacher cosine。完全不使用benchmark影像擬合。

## 恢復訓練與QAT

使用H200 Slurm compute nodes；本機只做程式修改與輕量測試。
`scripts/slurm_train_block_dyadic_youwei.sh`每次使用8GPU，最多同時兩份8GPU作業。

1. FP DW/PW恢復6000updates，scalar持續硬投影1/16。前1000updates在teacher-forced states
   上從原channel skip anchors漸變到shared scalars；student states再用3000updates混入，
   最後2000updates完全使用student。LR2e-5、seed80、feature loss weight0.5、embedding1、
   NMSE0.1，允許原有head BN/FC/features affines調整；stem與全部BN population stats固定。
2. 保留來源equalization座標，FP階段也使用對應的AdamW LR/eps/weight decay與FP64
   original-coordinate gradient clipping。不可因DW/PW QAT關閉就把座標metadata丟掉。
   Unsafe forward batches與真正非有限gradient batches分別計數、整批略過，超過原有上限停止。
3. FP恢復後立即跑完整IJB-C，標記`floating_recovery`；不匯出假的QAT整數payload。
4. 4/16與8/12 QAT都從同一份FP模型初始化，各自在MS1M影像搜尋等價DW/PW縮放；不改scalar
   skip graph，逐層及整網檢查浮點函數保持。來源equalization gains累乘保存。
5. QAT各5000updates：1000local＋2000mixing＋2000pure student，LR1e-5、seed81，其餘loss與
   head設定同FP階段。全程使用正式deployment精度，沒有extra bits。保留中途五組小驗證集、
   最後CUDA整數匯出／逐項驗證及完整IJB-C。

Slurm wrapper設定`DYADIC_SKIP=1`，一般trainer新增`--dyadic-skip`；既有channel-vector
weighted-sum及unweighted模式保持獨立。新checkpoint format為
`youwei-cyclic-dyadic-skip-qat-v1`，通用loader、integer verifier、IJB-C report與target checker
皆識別此format，並檢查每block恰兩個dyadic scalars。

完整IJB-C保留469375來源、938750原圖／flip views、23124templates及15658489官方pairs。
沿用baseline policy：任何一個view或fused embedding無效時，整張來源貢獻歸零，保留所有
templates／pairs與media分母；raw TAR仍為null，目標判定使用獨立記錄的diagnostic TAR。
異常來源張數與nonfinite views分開計數。訓練的`status.target_achieved=false`可能只是停用
early stopping，最終是否達標一律看完整IJB-C `target_96.json`。

## 驗證

88項focused regression通過，包括兩個scalar形狀、一次DW與shared residual、FP恢復時仍
hard dyadic、負半整數rounding、梯度、training-only skip homotopy、precision轉換、嚴格
checkpoint reload、DC-only精確mask export及target metadata防錯。全部Slurm scripts語法通過。

Lattigo v6.2.0對scale bits2/4/6/8/12/16/20及slot gains1/128/8192的336cases、344064個
coefficients比對零mismatches，包含constant masks與round-half-away的情況。
證據：`outputs/youwei_encoder_check_dyadic_4_16_6_2.json`；codec沒有更動。

實驗的job IDs、checkpoint與實測結果另存版本化validation紀錄；通過上述程式測試不等於
已達到辨識率目標。

## 本輪提交與初始化結果

初始化973702已完成（19s，H200 node162）：輸出
`work_dirs/youwei_block_dyadic_init4_001/student_initialized.pt`及`initialization.json`。
局部block NMSE平均0.0317655，但直接替換的整網在64張校準圖與64張holdout圖皆為nonfinite；
所以需要上述training-only channel→scalar homotopy與漸進student-state恢復，沒有將初始化
當成可以直接部署的模型。這些是MS1M訓練影像，不是IJB-C異常張數。

FP恢復job973777已在node141的8張H200執行，輸出`work_dirs/youwei_block_dyadic_fp4_001`；該job也會
評估完整FP-IJB-C。成功完成後，QAT4/16的973793與QAT8/12的973794才可並行啟動，各使用8GPU，
最多16GPU。輸出分別為`work_dirs/youwei_block_dyadic_qat4_001`及`youwei_block_dyadic_qat8_001`，
完整IJB-C放在各目錄名稱加`_ijbc`，CUDA整數payload與verification放在模型目錄。

曾遇到兩個GPU啟動失敗，均未做任何optimizer update，也沒有新checkpoint：973712在node016
只能看到7張GPU；973734在node144遇到CUDA device unavailable。依賴它們的973726/973727、
973738/973739均取消。重送時排除016、144及前輪NCCL異常的171。初次submit RPC雖socket
timeout，accounting證實973702已建立後即沿用，沒有重複提交初始化。

Wrapper會在訓練失敗但已有saved snapshot時仍做完整評估，並保留原training非零exit status，
避免把partial snapshot誤稱為完成訓練；沒有snapshot時明確失敗。若FP恢復job失敗，兩組QAT
dependency會取消。目前尚無新模型TAR，尚未宣稱達標。

完整設定、encoder證據與job紀錄：
[`validation/block_dyadic_skip_20261205.json`](validation/block_dyadic_skip_20261205.json)。

另一份恢復973755在node162的DDP初始化遇到NCCL2.18.6 system error，仍未做任何optimizer
update，dependencies973757/973758取消。新的973777及973793/973794改用同機Socket/loopback，
停用NCCL P2P、SHM與IB，保留INFO診斷；不改模型、dataset或訓練配方。這份配置已在node141
完成8GPU DDP初始化與數百次finite optimizer updates；這不等於診斷或修復了其他節點。
當時仍在channel→scalar homotopy及teacher-forcing階段，沒有新模型的standalone accuracy或TAR。

第一次step1000純scalar standalone驗證已完成：CPLFW89.6833%、CALFW95.55%，兩者無nonfinite；
LFW1筆、CFP-FP6筆、AgeDB18筆nonfinite，這三組accuracy=null。共25/62000筆nonfinite fused
embeddings，不能換算成IJB-C異常來源圖張數。Step1350時skip transition已為1、student-state
mix約0.116；6000-step恢復仍未完成，也沒有新IJB-C TAR或達標宣稱。

## 第一輪完整結果與固定scalar微調

恢復973777、QAT973793/973794均已完成，各自保留全部官方IJB-C來源／templates／pairs，
沿用上述zero-invalid-source scoring：

| 模型 | TAR%@FAR1e-4 | 異常來源 | Nonfinite views |
|---|---:|---:|---:|
| Dyadic scalar FP，6000updates | 95.694636 | 7 | 11 |
| 4/16/6/2 QAT，5000updates | **95.413407** | **10** | **17** |
| 8/12/6/2 QAT，5000updates | 91.890372 | 15 | 23 |

兩份QAT皆通過120組masks、51904512個CUDA整數coefficients核對，另逐一驗證48個skip masks
只含正確DC integer、其餘係數皆0。TAR仍未達96%；這些不是已達標模型。

4/16的CPU參數檢查發現32/48個latent距離rounding分界小於0.02個grid units；前後snapshot
的部分effective scalars也會改變。此為量化抖動的線索，不是已證明全部accuracy損失的原因。
下一輪使用`FREEZE_DYADIC_SKIPS=1`，先將latent snap到目前inference的dyadic值並凍結，
再讓其餘DW/PW與既有head適應固定mask。FP及QAT單元測試均驗證snap/freeze前後forward
完全相同，且optimizer不再包含scalar參數；部署圖、degree及scale預算都不變。

已存在QAT模型的微調使用`CALIBRATE=0`，避免再次更動量化座標；其餘座標metadata仍保留。
`INITIAL_MIX=1 LOCAL_STEPS=0 RAMP_STEPS=1 SKIP_TRANSITION_STEPS=0`可從第一步直接使用
完整student。90項focused regression及Slurm script語法檢查通過。

固定scalar的FP與QAT微調job分別為974051、974052，從各自原本final checkpoint開始，
3000updates、LR3e-6、seed82，optimizer重置、全程pure student、不重新做equalization。
各自輸出`youwei_block_dyadic_fp4_fixed_001`與`youwei_block_dyadic_qat4_fixed_001`，
結尾仍做完整IJB-C，QAT另做CUDA整數驗證。

若固定scalar的QAT仍未達標，可用`calibrate_dyadic_head.py`做訓練資料的線性head對齊。
這只重用`controlled_degree2.calibrate_linear_head`中的ridge與fold數學函數，不呼叫其
IJB-C影像校準流程。此處只用32768張MS1M訓練圖擬合、8192張source-disjoint訓練圖選ridge，
每圖原圖與flip兩個views；identity是候選，不使用任何IJB-C影像或pair labels擬合。

對齊的`A*y+b`會離線摺入原本`fc.weight/fc.bias`，不新增inference layer／operation，
BN buffers與trunk／dyadic masks全保持不變。測試驗證完整backbone輸出等價，以及全部trunk
整數coefficients不變；額外四項既有alignment數學測試亦通過，共95項focused regression。
實際GPU校準也檢查fold前後輸出，並限制state changes只能是上述兩個FC tensors。
選ridge只看MS1M holdout teacher cosine，是否改善TAR仍須完整IJB-C。

`scripts/slurm_align_dyadic_head_youwei.sh`在source QAT已達96%且異常來源合格時直接跳過，
避免無必要的校準；否則有holdout改善才保存candidate並做CUDA整數驗證／完整IJB-C。

## 固定scalar及head對齊的完整結果

974051、974052、974089均COMPLETED，正式IJB-C結果如下（相同zero-invalid-source policy）：

| 模型 | TAR%@FAR1e-4 | 異常來源 | Nonfinite views |
|---|---:|---:|---:|
| FP4固定scalar，額外3000updates | 95.807128 | 7 | 14 |
| QAT4固定scalar，額外3000updates | 95.423633 | 10 | 17 |
| 上述QAT加MS1M訓練資料head alignment | **95.469653** | **10** | **17** |

Head alignment選ridge0.001，訓練資料holdout cosine loss由0.0273621降至0.0257164；
GPU fold最大差3.66e-6，只有fc.weight/fc.bias改變。兩個新QAT都通過CUDA整數驗證；
仍未達96%，不能將holdout改善視為目標通過。

接著比較較佳FP4固定模型重新QAT，以及3/17/6/2配置。後者先以FP4固定checkpoint為
`SKIP_ANCHOR`，1000updates逐步轉成1/8格點，再做正式QAT；轉換後固定scalar，避免
STE格點抖動。新的endpoint regression驗證4→3 bits homotopy在0仍為原FP4，在1為新FP3。
`DISTILL_TEACHER`可指定原始spatial float teacher作訓練監督；等價參數校準仍使用原本
folded QAT teacher。原始teacher的7×7 target僅在loss補零，student64位置保持live。

99項focused tests通過，Lattigo增加3/17 bits後432cases、442368coefficients零mismatches。
證據：`outputs/youwei_encoder_check_dyadic_3_17_6_2.json`。3/17/6/2總scale仍為2^28，
沒有增加inference operations或degree。實驗結果必須由各自完整IJB-C另行確認。

本輪job：974169恢復FP3（3000updates，LR1e-5，seed84，前1000步skip homotopy）；
974170從FP4固定模型重新校準並做4/16/6/2 QAT（5000updates，LR5e-6，seed85，
全程pure student、feature weight0.25、original float teacher）。974174依賴974169成功，
再做同配方的3/17/6/2 QAT（seed86）。最多同時兩個8GPU jobs；排程順序與輸出目錄
收錄於validation紀錄。此輪保留固定skip scalars，只更新DW/PW及原有head。
