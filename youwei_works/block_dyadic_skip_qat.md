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
| 低分母scalar，追加實驗 | 3 | 17 | 6 | 2 | 28 |
| 保留前輪分配的對照 | 8 | 12 | 6 | 2 | 28 |

兩條parallel skip branches各使用同一個skip scale，serial路徑只計一次。
第一組scalar格點1/16；同一份FP恢復模型轉成1/256格點的對照初始化時，原有scalar都仍可
精確表示。DW呼叫次數、參數原有的BN/gate folding與名義scheme3 HE排程均保持。
這仍是weight-encoding QAT；真實ciphertext RNS/rescale/BTS與新constant-scalar executor
需要另外驗證，不能用nominal ledger或FP32結果代替。首輪message-rounding proxy關閉。

首輪與參數校準使用已達標的folded QAT teacher：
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

101項focused regression通過，包括兩個scalar形狀、一次DW與shared residual、FP恢復時仍
hard dyadic、負半整數rounding、梯度、training-only skip homotopy、precision轉換、嚴格
checkpoint reload、DC-only精確mask export及target metadata防錯。全部Slurm scripts語法通過。

Lattigo v6.2.0對scale bits2/3/4/6/8/12/16/17/20及slot gains1/128/8192的432cases、442368個
coefficients比對零mismatches，包含constant masks與round-half-away的情況。
證據：`outputs/youwei_encoder_check_dyadic_3_17_6_2.json`；codec沒有更動。

實驗的job IDs、checkpoint與實測結果另存版本化validation紀錄；通過上述程式測試不等於
已達到辨識率目標。

## 本輪提交與初始化結果

初始化973702已完成（19s，H200 node162）：輸出
`work_dirs/youwei_block_dyadic_init4_001/student_initialized.pt`及`initialization.json`。
局部block NMSE平均0.0317655，但直接替換的整網在64張校準圖與64張holdout圖皆為nonfinite；
所以需要上述training-only channel→scalar homotopy與漸進student-state恢復，沒有將初始化
當成可以直接部署的模型。這些是MS1M訓練影像，不是IJB-C異常張數。

初始化與首輪恢復曾遇到三次啟動失敗，皆未做optimizer update／產生checkpoint：
973712在node016只見7張GPU；973734在node144遇到CUDA unavailable；973755在node162
遇到NCCL system error。後續排除016、144、171，使用同機Socket/loopback，停用NCCL
P2P／SHM／IB，已在多個compute nodes成功完成8GPU訓練。啟動失敗的dependencies均取消。

Wrapper在訓練失敗但已有snapshot時仍做完整評估，保留原training非零exit status；
無snapshot時明確失敗。不能把partial snapshot當成完成訓練。初始化的sbatch RPC曾timeout，
先用accounting確認job已建立，未重複提交。完整job、checkpoint、設定與結果保存於
[`validation/block_dyadic_skip_20261205.json`](validation/block_dyadic_skip_20261205.json)。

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
固定scalar微調使用`FREEZE_DYADIC_SKIPS=1`，先將latent snap到目前inference的dyadic值並凍結，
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
整數coefficients不變；額外四項既有alignment數學測試亦通過；加上3-bit與coarser homotopy後共101項focused regression。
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

101項focused tests通過，Lattigo增加3/17 bits後432cases、442368coefficients零mismatches。
證據：`outputs/youwei_encoder_check_dyadic_3_17_6_2.json`。3/17/6/2總scale仍為2^28，
沒有增加inference operations或degree。實驗結果必須由各自完整IJB-C另行確認。

本輪job：974169恢復FP3（3000updates，LR1e-5，seed84，前1000步skip homotopy）；
974170從FP4固定模型重新校準並做4/16/6/2 QAT（5000updates，LR5e-6，seed85，
全程pure student、feature weight0.25、original float teacher）。974174依賴974169成功，
再做同配方的3/17/6/2 QAT（seed86）。最多同時兩個8GPU jobs；排程順序與輸出目錄
收錄於validation紀錄。此輪保留固定skip scalars，只更新DW/PW及原有head。

974169的FP3恢復已完成：完整IJB-C TAR95.82758091731861%@FAR1e-4、7張異常來源、
11個nonfinite views，checkpoint為`work_dirs/youwei_block_dyadic_fp3_fixed_001/student_final.pt`。
SHA256：`4a0ac9a033a13de4ce63c89dd45fec6f910beacab45e960d79902e6e304fe871`。
這是DW/PW尚未量化的恢復模型，不能當成最終QAT成果；仍未達96%。

後續head alignment可使用與該輪訓練相同的original float teacher；loader明確保留它的
spatial forward，不能經通用cyclic轉換後冒充原始teacher。測試逐位核對原spatial與saved
cyclic QAT兩種teacher輸出，並拒絕BGR metadata；目前共101項focused tests通過。

## 較佳FP重新QAT與訓練標籤metric

974170已完成：4/16/6/2 QAT TAR95.53612517257248%、11張異常來源、18個nonfinite views；
974240的original-teacher head alignment後為95.56680472465102%，異常計數不變。
兩者均通過51904512個CUDA整數coefficients及48個exact scalar masks驗證；仍未達96%。

`calibrate_dyadic_metric.py`提供另一種既有FC校準：僅從MS1M訓練身分標籤估計pooled
within-class covariance C，再測試`W=[(1-rho)I+rho*C/mean(diag(C))]^(-1/2)`，
rho固定候選0/.05/.1/.2/.4/.6/.8。W正規化Frobenius norm，維持平均方向增益為1；
rho上限避免接近奇異的whitening。它不新增inference operation，W離線fold進原FC。

此流程重用source SHA吻合的MS1M原圖／flip caches；每張圖先fuse，再做角度metric統計。
fit與holdout來源影像分開，但可能有相同訓練identity。只用fit估covariance；holdout身分
標籤形成全部同身分不同來源pairs，以及固定seed、有放回抽樣的1000萬不同身分pairs。
以訓練holdout TAR@FAR<=1e-4選rho，identity為候選且同分優先，不使用IJB-C選rho。
至少2048個holdout genuine pairs才擬合，避免小樣本選擇；早期8192張holdout只有455pairs，
所以3-bit head/cache job改為65536 fit＋65536 holdout。尚未啟動的974241取消，改974287，
並非失敗／重跑訓練。所有metric診斷數字都是MS1M source-pair結果，不能當成IJB-C TAR。

若訓練holdout沒有改善，不產生新checkpoint；有改善才檢查實際GPU FC fold等價、
僅fc.weight/fc.bias改變，再做CUDA整數驗證與完整IJB-C。106項focused tests通過，
包含pooled covariance、bounded shrinkage、label-correct pairs、strict FAR ties及cache fusion。

Metric jobs為974300（4/16/6/2）及974302（3/17/6/2）；前者用974299的新大樣本cache，
後者用974287的cache。974299的head alignment完整IJB-C為95.52589865521297%、11張異常；
增加擬合資料沒有改善IJB-C，不能只用teacher holdout改善挑選部署模型。
974300已完成：65534張fit／65534張holdout、29940個holdout genuine pairs與1000萬sampled
impostor pairs，全部whitening候選均未勝過identity，因此沒有產生新FC／新checkpoint，
沒有增加IJB-C benchmark。這個訓練holdout的98.0862%是MS1M診斷，並非達成IJB-C目標。

974174的3/17/6/2 QAT已完成：TAR95.68952293296518%@FAR1e-4、10張異常來源、
14個nonfinite views；checkpoint `work_dirs/youwei_block_dyadic_qat3_fixed_001/student_final.pt`，
SHA256 `010c77df0c2357a44b3c74e1e1cc2bf8b14ac257022ef762613d85bf4ddbbd4c`。
120組masks、51904512個CUDA coefficients與48個exact DC masks驗證通過；這是目前
已完成方法②的最佳QAT，仍未達96%。

追加純student微調比較feature loss weight0.05（原0.25）；兩臂同一來源與sampler seed，
一臂維持horizontal flip，另一臂加作者現有low-resolution／photometric augmentation各5%。
訓練影像仍先轉RGB；teacher與student看相同增強影像；crop機率維持0。這些都是訓練時
資料變換，推論圖不改。`--lowres-prob`／`--photo-prob`預設0，驗證必須有限且在[0,1]。
保留全部teacher／student／gradient異常batch計數與原停止上限，並以完整IJB-C驗收。

974287的3-bit head alignment結果為**95.72020248504371%**、10張異常來源／14個nonfinite views；
模型`work_dirs/youwei_block_dyadic_qat3_fixed_head_001/student_aligned.pt`。974302的metric
在MS1M holdout選rho0.1，只多通過29940個genuine pairs中的2個；完整IJB-C卻降到
95.6281638288081%，所以不採用。兩者CUDA整數驗證均通過，沒有改動trunk masks。
目前方法②最佳為上述95.7202%，仍未達96%。

降低feature weight的兩臂為974345（不加新增強）與974346（lowres／photo各5%），
各3000updates、LR3e-6、seed88、固定3-bit scalar、CALIBRATE=0，從同一份QAT3 final出發。
974346在974302結束後才啟動，dependency僅維持最多16GPU，並不使用metric模型作init。

兩臂均完成：974345 TAR95.73042900240323%、10張異常／14個nonfinite views；974346為
**95.74065551976274%**、10張異常／17個nonfinite views。兩者51904512個CUDA整數係數
核對通過。最新最佳模型是`work_dirs/youwei_block_dyadic_qat3_augrefine_001/student_final.pt`，
SHA256 `28af78f9587f170465a85d26f50b2ce932ea1ac37fae04afcfa8f8987cf7550d`；仍未達96%。

## 訓練時的身分監督

`identity_prototypes.py`從MS1M訓練圖的original floating teacher embeddings建立固定分類中心。
同一張圖的原圖／flip先fuse並L2-normalize，再依訓練identity取平均並normalize；至少兩張
不同來源圖的identity才保留。重用65536＋65536的兩份訓練cache，這次兩份都作prototype
fit，原FC校準holdout不再是此loss的獨立validation；不使用任何IJB-C影像或標籤。

訓練加上固定prototype的CosFace cross-entropy：embedding與中心作cosine，正類扣固定
margin0.2、logit scale32。只有具有中心的訓練identity納入此項loss；其餘影像仍作原本的
teacher distillation。DDP依global known-source count正規化loss，某rank沒有已知identity時
也可安全完成backward。新增loss／normalization／softmax全部只在訓練，不在encrypted
forward。Prototypes不註冊為student module、parameter或buffer，也不放進inference state_dict。
模型只保留prototypes的來源與SHA metadata；DW次數、scalar grid與28-bit預算不變。

111項focused tests通過，涵蓋prototype identity均值、排除singleton、錯誤teacher拒絕、
unknown labels、prototypes凍結、跨rank masked loss梯度與global mean相同，並驗證實際
supervised optimizer update後仍只匯出原有dyadic backbone。先在GPU server跑真資料2-step
DDP smoke與五組驗證，確認後再比較兩個預先指定的classification loss weights。

974415在GPU server完成prototype fit：131066張有效訓練圖，36448個identity，每個至少兩張
來源圖，覆蓋整個MS1M訓練集約53.5842%的影像。974416在8張H200上完成2步更新及五組
驗證，無teacher／student／gradient異常batch；原stem、BN buffers與skip scalars不變，
150個可訓練parameter tensors更新，state_dict keys保持完全相同，沒有分類器tensors。

正式兩臂4000updates、LR1e-6、feature weight0.1、seed90，均從95.7407%的QAT3模型出發，
不重新equalize、不加lowres／photo，classification weights為0.02與0.1。0.1組job974436；
0.02原job974435在node029只見7GPU，CUDA初始化前失敗、無optimizer update／checkpoint，
排除029後以相同設定重送974440到剛通過smoke的node124。兩臂合計最多16GPU。

974440在node124等待資源期間，agent嘗試取消固定節點限制；取消動作與pending→running
轉換競速，誤中止了剛開始的22秒作業，至少已有1次logged update，尚無checkpoint。
此為agent排程失誤，不是模型或GPU故障；partial001目錄及log保留。以相同source、seed與
loss從頭重跑974452，輸出改為`work_dirs/youwei_block_dyadic_qat3_proto02_002`，未使用partial
模型。974436的0.1組不受影響。兩組目前皆在健康的8GPU nodes更新，未宣稱新TAR達標。

Prototype loader驗證精確teacher SHA；後續版本亦在dataset builder完成後驗證完整
training label-index檔SHA，防止classifier class mapping對到不同的訓練identity順序。
本輪已另用同一helper核對實際artifact與資料，確認SHA一致；此guard不改loss或數值計算。
111項focused tests再度通過，包括錯誤teacher／label-index拒絕。

精簡的最新結果與best checkpoint入口：
[`validation/block_dyadic_skip_latest.json`](validation/block_dyadic_skip_latest.json)。
其中MS1M分類／校準診斷不能當成IJB-C成果；pending experiments要完整跑完才列入best。

## 身分監督本輪完整結果

兩臂已完成全部4000updates與官方IJB-C：0.1權重974436為95.75599529580201%，
0.02權重974452為**95.78667484788056%**。兩者均10張異常來源／17個nonfinite views，
120組masks、51904512個CUDA係數、48個exact DC masks核對通過；尚未達96%。
最佳checkpoint是`work_dirs/youwei_block_dyadic_qat3_proto02_002/student_final.pt`，
SHA256 `89ea6eac2aa4cf552820eb2a1794ecade675de66ceffd41f743b71b5f64c8950`。
已用標準inference loader重新載入並確認backbone無分類器tensors；只有TAR門檻檢查未通過。

使用者要求繼續，下一階段先測試可離線摺疊的channel-state gauge，降低channel→scalar的
結構近似，仍維持每block一次DW、兩個dyadic skip scalars與總scale2^28。尚無此階段新結果。
