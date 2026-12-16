# 32-bit scale：先單次DW，再按完整IJB-C決定folded DW

來源為`work_dirs/youwei_ijbc_qat_budget_6_16_10_001/student_final.pt`，
SHA256 `72691b1c5ffcbf877f399e4a6fd1cfbe4d2412d5fd55c1fd0a6df260bfcd5338`。
來源完整IJB-C TAR=96.03722452318863%@FAR1e-4，nonfinite來源7張；來源的skip與bias是FP。
本輪完整IJB-C已完成：單次DW為95.8071%，folded DW為96.0219%，後者符合
TAR>96%@FAR1e-4與invalid來源<50的trunk encoding-aware目標。來源辨識率僅供對照。

## 本輪scale與forward

`encoded_skip_qat.py`新增獨立checkpoint格式`youwei-cyclic-encoded-skip-qat-v1`，
不改動舊28-bit模型、dyadic模型或原32-bit模型的行為。

|實際編碼項目|bits|備註|
|---|---:|---|
|s0、s1|8|兩套channel vector平行編碼，預算只計一次skip scale|
|單次DW|16|BN已摺入權重|
|PW1|6|BN已摺入權重|
|PW2|2|BN與plaintext sigmoid gate已摺入權重|
|三個trunk affine biases|32|加法PT的message-scale假設；不乘進四項weight-scale預算|

四項weight scale乘積為2^32；checkpoint `budget.dw_bits=24`是skip+DW小計，
真正部署DW scale為2^16，以`weighted_scale_budget`與`encoding_policy`為準。
Bias scale2^32必須由實際HE executor對齊其加法處的Ct scale，不能只改metadata來對齊。
此版不執行真實RNS rescale、key switching、BTS或舊28-bit SAM4 message proxy。

```
m = Q8(s0)*current + Q8(s1)*previous
u = cyclic64_DW(m, Q16(W_DW)) + Q32(b_DW)
g = PW1(u, Q6(W_PW1)) + Q32(b_PW1)
y = m + PW2(u*g, Q2(W_PW2)) + Q32(b_PW2)
```

Q為實際periodic CKKS mask encode → coefficient scale → half-away-from-zero
rounding → decode，經STE回傳梯度。不是直接對每個float weight做均勻round。
24blocks的s0/s1仍各有512個channel參數；不改成shared scalar、不移除skip。
Trunk的64個位置保持live，degree2 bilinear product與多項式深度不變；沒有新activation近似。

## 其他需要encode的常數

|常數|本輪處理|
|---|---|
|trunk BN乘法及gate sigmoid常數|離線融合進DW/PW權重；沒有獨立加密sigmoid|
|trunk三個BN/gate affine biases|本輪納入encoding QAT與整數匯出；各block只加一次DW bias|
|stem conv+BN、head BN+FC+features|現行QAT維持FP；HE executor確實需要boundary masks及bias，尚未納入此版QAT|
|stem/head的packing、fold、選取masks|必須按boundary executor實際full-slot packing另驗；不可用channel-periodic codec冒充|
|trunk pad/crop、rotations、bilinear product|PyTorch操作本身沒有新增可學習常數；HE排程若以PT mask實作，仍須executor驗證|
|輸入對齊／正規化、template聚合、embedding L2/cosine|現有明文前後處理；移入加密域需另行設計|

所以此版目標是**trunk權重、skip及bias encoding-aware accuracy**，不是完整密文推論accuracy。
`encoding_scope`明列未覆蓋項，報告保留`ciphertext_inference=false`。

## GPU流程與條件式fallback

Slurm script：`scripts/slurm_encoded_skip32_youwei.sh`，每job一台8×H200。
先以MS1M訓練影像作校準，64張fit+64張holdout，沒有IJB-C影像或pair labels。
先做已驗證的bilinear座標2/20/6等價轉換，再初始化新的32-bit四項模型；
等價只成立於中間的舊mask lattice轉換，不宣稱加入skip量化後仍等價。
每block搜尋既有DW/PW的power-of-two reparameterization，依含skip與bias encoding的
block-output NMSE選擇。保存原座標optimizer所需的累積equalization gains。

再以完整5000步schedule前2個updates做真實8-rank smoke；核對step、正式scale、
skip確有更新、參數有限、stem/head及BN population buffers固定，通過才開始完整5000步。
QAT用原始spatial FP checkpoint作固定teacher、global batch256、LR5e-6、feature0.25、
embedding1、NMSE0.1、seed96，完整student forward，沒有extra precision或精度warmup。
Teacher forcing只供現有trainer介面；INITIAL_MIX=1，沒有混用teacher states作推論。

完成後做CUDA整數匯出／逐項驗證、獨立完整IJB-C、32-bit target檢查。
單次DW每block8組PT（DW/PW1/PW2、s0/s1、三個bias），共192組。

**只有一次DW的完整IJB-C TAR<96%**，第二個`afterok` job才做folded-DW校準與QAT。
其分支直接量化兩套`W_DW*s0`、`W_DW*s1`，scale2^24；residual的s0/s1仍各以2^8編碼。
PW與bias scales相同，共216組PT。兩次DW結果相加後DW bias只加一次；
不先把DW或s0單獨量化後再融合，避免重複rounding。FP時兩種forward等價，量化後可不同。
Fallback從同一份已驗證原32-bit checkpoint初始化，記錄各自provenance。

Fallback須核對parent report、target及checkpoint hash；前段失敗／不完整不能觸發。
若TAR已>=96但其他檢查失敗，停止調查，不能當成準確率不足而自動切換架構。
沿用原政策：<50張invalid來源，整張來源貢獻歸零，保留469375來源、23124templates、
15658489官方pairs；raw unmodified TAR若有invalid仍為null。

## 驗證

127項focused tests全通過，新增的2項smoke／fallback測試亦通過（後續focused rerun38項全過）。
測試含兩種DW的次數與公式、skip/DW/PW/bias梯度、完整整數PT roundtrip、bias payload損壞拒絕、
strict checkpoint reload與policy/budget篡改拒絕、FP兩種forward等價、完整student endpoint、
32-bit目標驗證、smoke更新與凍結參數、fallback資料與hash及準確率條件。
Lattigo encoder對照須涵蓋bits2/6/8/16/24/32；證據另記於validation JSON。

本輪Lattigo v6.2.0對照已完成：288cases、294912coefficients、零mismatch，
slot gains1/128/8192，`nonzero_off_stride=0`。這證明encoder實作一致，不是零量化誤差。

首輪job1050713在smoke第2步的小型驗證遇到`finite unit embeddings`例外，
未開始完整QAT或IJB-C，job1050714由Slurm因依賴失敗自動取消。
修正verification evaluator：有限embedding的FP32 norm若overflow，只對該向量以FP64
計算L2 normalization；普通向量保持原FP32計算逐位相同。NaN、Inf、零向量仍無效，
新增`fp32_norm_overflows_normalized_in_fp64`診斷計數，不修改IJB-C來源歸零政策。
含極大有限embedding與一般值保持相同的新增測試，後續48項focused tests全過。

重試job1050730在25a-hgpn025執行單次DW流程，輸出suffix為`single_dw_002`；
job1050731為`afterok:1050730`的條件式folded fallback，輸出suffix為`folded_dw_002`。
任一時刻最多使用8GPU。實際完成狀態與新IJB-C結果以
[`validation/encoded_skip32_20261216.json`](validation/encoded_skip32_20261216.json)及各自
`work_dirs/youwei_encoding32_single_dw_002_ijbc/target_96.json`、
`work_dirs/youwei_encoding32_folded_dw_002_ijbc/target_96.json`為準。

## 完整IJB-C與交付核對（2026-12-16）

兩個job均完成5000次正式QAT更新、CUDA整數驗證及全量IJB-C。
1050730耗時38m43s，TAR低於96%，因此依約啟動1050731，後者耗時43m45s。

|模型|TAR@FAR1e-4|invalid來源|nonfinite原圖|nonfinite flip|nonfinite views合計|目標|
|---|---:|---:|---:|---:|---:|---|
|一次DW|95.8071278826%|4|4|4|8|未達96%|
|folded兩次DW|**96.0218847471%**|**4**|**0**|**4**|**4**|**通過**|

兩者actual FAR均為9.994288612547199e-5，zero fused embeddings及zero templates均為0。
完整覆蓋469375張來源、938750個views、23124templates、15658489pairs；
沿用整張invalid來源貢獻歸零、保留所有官方pairs的政策。原始未修改TAR仍為null。
Folded比一次DW提升0.2147568645個百分點；此結果不是完整ciphertext推論成績。

選出模型：`work_dirs/youwei_encoding32_folded_dw_002/student_final.pt`。
SHA256：`f8589e71335160b92d9898b990fefa403ec9597beb33240693b5463c9684fad8`。
CUDA payload同目錄`coefficients_cuda.pt`，SHA256
`fadbb7f683b0fcb03f6980155a0246fe44b449afc37077e63ddd5a800e0c2d46`。
完整報告：`work_dirs/youwei_encoding32_folded_dw_002_ijbc/report.json`，
`target_96.json`的`target_achieved=true`，所有目標檢查通過。

本次交付audit重新strict reload兩個實際checkpoint、檢查全部參數有限，並重新計算
checkpoint與payload檔案hash，與IJB-C、target及CUDA整數驗證報告逐項一致。
一次DW驗證192組、51978240個整數係數；folded驗證216組、53551104個係數，
與各自CUDA QAT runtime的effective masks逐項差為0。包含兩套skip與三組bias。
Stem/head及所有BN population buffers相對來源保持一致；47組實際使用的skip參數均有更新。
首block的previous輸入固定為0，其s1保持不變，仍保留48組512-channel vector參數。

訓練兩版均略過11個nonfinite teacher batches、0個nonfinite gradient batches；
一次DW／folded分別略過10／2個unsafe student batches。這些只影響訓練，
IJB-C仍包含全部來源。Trainer `status.json/target_achieved=false`是五組小型verification
early-stop指標，不能用它否定獨立IJB-C的`target_96.json`通過結果。

Stem/head boundary PT、bias加法的真正Ct scale對齊與rescale/BTS仍未驗證，
部署需使用所保存的policy及payload，不可把兩套folded masks替換成一次DW。
兩版完整audit另存各自目錄的`final_audit.json`；版本化驗證記錄已更新。
