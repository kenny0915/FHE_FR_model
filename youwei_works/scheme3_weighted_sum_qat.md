# 方案③的 weighted-sum → 單一 DW QAT

## 目標與 forward

以既有 folded QAT `student_final.pt` 作初始化與凍結的蒸餾 teacher。來源
`work_dirs/youwei_folded28_encoding_001/student_final.pt` 的 SHA256 為
`093eed0856e286f9270d3814088a856e7b47e65af0412f3f1f8bb580a1075f8a`。
24 個 blocks 都改成這個 student forward，保留 learned per-channel `s0/s1`。

1. 兩套 skip masks 各自用 CKKS channel encoder 量化，先得到
   \(m_t=Q_{s}(s_{0,t})\odot x_{t-1}+Q_{s}(s_{1,t})\odot x_{t-2}\)。
2. 一套 BN-folded DW mask 對 \(m_t\) 做一次 cyclic64 DW，DW bias 只加一次。
   PW1 gate 與 DW 結果做逐點乘積。PW2 的 bias 與權重包含 BN 及 sigmoid scalar gate。
3. PW2 結果與同一份 \(m_t\) 相加得到 \(x_t\)。第一個 block 的第二份狀態是零。

首組部署 scale **skip/DW/PW1/PW2 = 8/12/6/2**，四項乘積為 \(2^{28}\)。
兩個 skip masks 平行使用相同的 scale，帳本只計一次。Checkpoint 的 `budget.dw_bits=20`
是 skip 和 DW 的小計，實際 DW mask 用 `weighted_scale_budget.dw_bits=12`。
來源配置的 `17/3/6/2` 是兩套 folded masks 各自以 \(2^{20}\) 編碼，不能直接當成
先 weighted sum 的獨立 mask 設定。

單張影像的未訓練敏感度測試中，只有切點改成單一 \(2^{20}\) DW、skip \(2^{17}\)
已使相對 embedding L2 偏移 4.31%。全 24 blocks 直接換成 8/12/6/2 時出現非有限
embedding，10/10/6/2 則有約 96% DW channels 的整套 mask 為零。因此首輪從
skip/DW 暫時各加 8 bits 開始，用前 1000 個 update 的 local distillation 降回
8/12，再做 1600 個 update 的 mixing ramp 與 1000 個 update 的完整 student forward。
暖身額外 bits 只作用於 training forward。評估與整數匯出直接用部署 scale。
8/12 是起始試驗組，保留 7/13 供同預算對照，兩組都以實測收斂與驗證分數選擇。

預設量化 skip/DW/PW1/PW2 權重，使用 STE。選用 `--weighted-sum-rescale-proxy` 後，
在精度暖身完成才對 PW1、平行 DW 及乘積 rescale 位置做明文 message rounding。
Proxy 使用既有方案③實測排程的名義 scale，保留 PW1 bias 在 rounding 之後。
RNS rescale、key switching、BTS 與兩路 Ct scale 對齊由 HE executor 驗證。

## GPU 啟動

先沿用伺服器既有的 `PYTHON`、`ADAFACE_REPO`、`DATA_ROOT`、`VAL_ROOT`、
`REFERENCE` 和 `IJBC_ROOT`。`REFERENCE` 是五組 verification 的來源報告，
`IJBC_ROOT` 是含 `meta/` 和 `loose_crop/` 的完整 IJB-C 目錄。在已取得 GPU 配置的
repo 根目錄執行，將 `NGPU` 設成該配置提供的 GPU 數量。

```bash
INIT=$PWD/work_dirs/youwei_folded28_encoding_001/student_final.pt
OUT=$PWD/work_dirs/youwei_scheme3_weighted_sum_8_12_6_2_001
ENCODER=$PWD/outputs/youwei_encoder_check_weighted_sum_8_12_6_2.json

sha256sum "$INIT"
"$PYTHON" -m youwei_works.verify_encoder --scale-bits 2 6 8 12 --output "$ENCODER"

"$PYTHON" -m torch.distributed.run --standalone --nproc-per-node "$NGPU" \
  -m youwei_works.train_progressive_recovery --stage qat --weighted-sum-dw \
  --weighted-sum-skip-bits 8 --weighted-sum-extra-bits 8 --weighted-sum-warm-steps 1000 \
  --init "$INIT" --teacher "$INIT" --encoder-evidence "$ENCODER" \
  --adaface-repo "$ADAFACE_REPO" --data-root "$DATA_ROOT" --dataset ms1m-retinaface-t1 \
  --validation "$VAL_ROOT" --reference "$REFERENCE" --output "$OUT" \
  --steps 3600 --local-steps 1000 --ramp-steps 1600 --initial-mix 0 \
  --batch-size 32 --lr 1e-5 --feature-weight 0.25 --embedding-weight 1 --nmse-weight 0.1 \
  --eval-every 1800 --no-early-stop --screen-student-batches
```

這組把 stem/head 與 BN population statistics 固定，更新 trunk 包含兩套 skip 權重。
使用 Slurm 既有的 `scripts/slurm_progressive_youwei_recovery.sh` 時，另有
`WEIGHTED_SUM_DW=1`、`WEIGHTED_SUM_SKIP_BITS`、`WEIGHTED_SUM_EXTRA_BITS`、
`WEIGHTED_SUM_WARM_STEPS`、`WEIGHTED_SUM_RESCALE_PROXY` 對應旗標。
若小樣本仍出現非有限 student，先查 `metrics.jsonl`、被跳過的 batches 和各層誤差，
再確認第一批 pure student 的結果。對照 7/13 時，使用新輸出目錄且 encoder evidence
改覆蓋 2、6、7、13。保留 warmup 與最終部署設定的 checkpoint provenance。

## 驗證與交付

```bash
CKPT=$OUT/student_final.pt
"$PYTHON" -m youwei_works.export_ckks \
  --checkpoint "$CKPT" --device cuda --output "$OUT/coefficients_cuda.pt"
"$PYTHON" -m youwei_works.verify_integer_export --checkpoint "$CKPT" \
  --coefficients "$OUT/coefficients_cuda.pt" --output "$OUT/integer_verification.json"
"$PYTHON" -m torch.distributed.run --standalone --nproc-per-node "$NGPU" \
  -m youwei_works.evaluate_ijbc --checkpoint "$CKPT" --mode cyclic --qat saved \
  --data "$IJBC_ROOT" --output "${OUT}_ijbc"
"$PYTHON" -m youwei_works.ijbc_target --report "${OUT}_ijbc/report.json" \
  --weight-scale-bits 28 --require-pass --output "${OUT}_ijbc/target_96.json"
```

- 新 format 為 `youwei-cyclic-weighted-sum-qat-v1`。保留 24 blocks、120 組整數 masks
  與完整 standalone verification，檢查每層 DW 的 `max_abs_integer`，留意整層零 mask。
- 比較和 folded teacher 的明文 embedding、完整 IJB-C TAR，以及 non-finite 來源數量。
  沿用既有驗收標準 TAR ≥ 96% @ FAR \(10^{-4}\)、invalid source ≤49，另保留原始
  embedding 結果與 zero-invalid-source diagnostic 的區別。
- 新 checkpoint 的 HE 驗收以 **同一份新 QAT checkpoint 的明文 embedding** 作參考，
  目標相對 L2 約 0.5%。使用同一 SAM4 Q27/P5，八個切點仍為 0-based
  1/4/7/10/13/16/19/22，在 PW2＋residual add 後刷新 \(x_t,x_{t-1}\)。
  兩路在 L3 進 S2C，refresh 後進 L9。切點之間只在 PW1 後共用一顆 28-bit q，
  點乘後立即 rescale。Skip 對齊只能用既有平行 rescale／BTS，獨立 normalization 為零。
  現有 folded DW executor 要改成採用這五種 masks 的單一 DW forward 才能執行新 checkpoint。

## 本機提交紀錄（2026-12-05）

已依上述8/12/6/2配方提交 training job `972663`，使用8張H200、global batch256、
3600updates、seed71、LR1e-5，採來源equalization對應的AdamW參數座標與
coordinate gradient clipping。精度暖身1000updates、local supervision1000updates、
mixing ramp1600updates，最後1000updates使用完整student states；第一組不開啟
選用的message-rounding proxy。初始化與teacher均為上述已達標folded checkpoint。

輸出目錄為 `work_dirs/youwei_scheme3_weighted_sum_8_12_6_2_001`。
成功訓練後，dependency job `972664` 會在CUDA以部署精度匯出120組masks、
逐項驗證整數係數，再跑完整IJB-C到同名加`_ijbc`的目錄，寫出`target_96.json`。
精度暖身期間的training loss不是正式部署辨識率，尚無本組完整TAR結果。

65項focused tests通過；Lattigo2/6/8/12/16/20-bit scales與1/128/8192 slot gains
共288cases、294912coefficients零mismatches，涵蓋部署scale與暖身端點。
完整啟動與設定紀錄：
[`validation/scheme3_weighted_sum_8_12_6_2_20261205.json`](validation/scheme3_weighted_sum_8_12_6_2_20261205.json)。

### 本輪結果：提前失敗，未維持 accuracy

Job972663在16m40s後以exit1停止，最後完成updates2614，並未跑滿3600。
觸發原因為original-coordinate gradient總norm非有限；最後49筆unsafe batches
被preflight跳過。後續972664因依賴失敗而取消，CUDA整數匯出／驗證及完整IJB-C
均未執行，因此沒有此模型的IJB-C TAR。

`student_final.pt`實際上是最後儲存的**step1800** snapshot，並非成功完成訓練。
驗證使用正式8/12/6/2、純student forward，沒有額外暖身bits或teacher輸入：

| 驗證集 | Accuracy | Non-finite fused embeddings |
|---|---:|---:|
| LFW | 71.8167% | 0 / 12000 |
| CFP-FP | null | 26 / 14000 |
| AgeDB-30 | null | 24 / 12000 |
| CPLFW | null | 4 / 12000 |
| CALFW | null | 10 / 12000 |

這是五組小驗證集，共64/62000筆非有限fused embeddings；不能當成IJB-C的異常張數。
CPU唯讀DW量化檢查發現1401/1536（91.21%）個spatial-offset plaintext masks
整組取整為零；不是91.21%的channels，也不是所有DW layers全零。各block的DW權重
relative L2量化誤差約74.1%–99.3%，顯示目前參數尺度在DW scale2^12下損失很大。
此診斷不是CUDA匯出等價檢查或真實HE測試，原始結果在輸出目錄的
`dw_quantization_audit_cpu.json`，亦收錄於上述版本化實驗紀錄。

## 方法①：固定8/12/6/2的等價縮放校準

`search_weighted_sum_equalization.py` 從已達標folded teacher轉成單一DW的weighted-sum
圖，在每個block搜尋`a=2^0..2^12`、`b=1/a`。使用既有參數變換：
DW affine乘a、PW1 effective weight除a²、PW1 effective bias除a，PW2保持不變。
所以u'=a*u、g'=g/a，量化前u'*g'=u*g，m_t與residual也不變；沒有新增inference
operation、mask、activation或多項式次數。四項deployment bits仍為8/12/6/2。

64張seeded MS1M訓練影像供選擇，另64張訓練影像只供holdout診斷，皆不使用benchmark
影像。選擇依據是部署精度的完整block輸出相對凍結teacher的NMSE，而非只看DW權重誤差；
同時記錄DW/PW1/PW2量化誤差與零masks，以避免將DW誤差單純移到PW1。
每個block及完整浮點embedding都檢查變換前後一致，並記錄量化後的訓練／holdout embedding。
此校準改善不代表已達到IJB-C目標，仍須QAT與完整辨識率評估。

使用`scripts/slurm_equalize_weighted_sum_youwei.sh`在H200校準，輸出
`equalization.json`和`student_equalized.pt`。來源的equalization gains會與新gains
**相乘合成**，供QAT optimizer使用正確的LR、epsilon、weight decay及gradient clipping座標；
沒有把新gains誤當成整條訓練lineage的總gains。初始化checkpoint保持QAT off以保存FP等價
證據，QAT trainer載入後會明確開啟部署量化。此方法不更動既有HE scale/BTS排程，也不
宣稱驗證了真實RNS或BTS誤差。

### 方法①的第二個校準範圍

選用 `PRODUCT_POWERS='-4 -3 -2 -1 0 1 2 3 4'` 時，搜尋
`a=2^0..2^12`、`b=2^q/a`，PW2 weight同時除以`a*b`；仍是同一個浮點函數。
這讓PW2也分攤量化誤差，不只在DW與PW1之間移動。每個block都包含identity與全部
reciprocal候選；選擇仍只看同一批MS1M訓練影像的部署NMSE。

此變體的內部product範圍乘上`2^q`（1/16..16），不是維持product範圍不變的
reciprocal版本。逐block的`product_range_gains`會寫入校準報告；四項encoder scales、
多項式次數、DW次數及名義HE scale ledger不變，但仍須真實HE測試確認message範圍與誤差。

第一組reciprocal校準job973296已完成：完整浮點embedding最大差異0；64張校準圖的
平均block NMSE從0.310639降至0.104936，DW全零offset masks從1496降至1167/1536。
但另64張訓練holdout圖仍有5張invalid，valid embedding對teacher的平均cosine僅0.00303，
不能解讀為辨識率恢復。初始化輸出`work_dirs/youwei_scheme3_reciprocal_equalization_001`。

QAT job973322使用該初始化、正式8/12/6/2（無extra bits），5000updates、seed72、
LR5e-6、1000local＋2000mixing＋2000pure-student，從已達標folded teacher蒸餾。
輸出`work_dirs/youwei_scheme3_reciprocal_qat_001`；成功後job973335進行CUDA整數匯出／
驗證及完整IJB-C。廣義DW/PW1/PW2校準輸出
`work_dirs/youwei_scheme3_joint_equalization_001`；job973352完成候選搜尋後在NCCL JSON gather
失敗，改為CPU Gloo後job973415成功，沒有更改模型的運算。平均block NMSE為0.0459132，
浮點embedding最大差異0；holdout無invalid，但valid embedding平均cosine僅0.06328。
DW零offset masks再降至945/1536。選到的product gain為4×1block、8×8blocks、16×15blocks。

第二組QAT為job973437，輸出`work_dirs/youwei_scheme3_joint_qat_001`，除了初始化與輸出目錄外沿用第一組設定（包括seed72）。成功後job973438使用
`scripts/slurm_verify_weighted_sum_youwei.sh`匯出、驗證與跑完整IJB-C。IJB-C各rank僅用CPU
Gloo barrier協調檔案，每rank的GPU inference完全獨立。完整版本化紀錄：
[`validation/scheme3_equalization_20261205.json`](validation/scheme3_equalization_20261205.json)。
下列為啟動與中間驗證紀錄；完整結果見本文最後一節。

第一組step2000的五組standalone verification相較step1000，nonfinite fused embeddings
由137降至2/62000；LFW79.2333%、CFP-FP56.2%、AgeDB56.6167%、CALFW63.9333%，CPLFW因2筆
nonfinite而accuracy=null。這仍未維持來源的辨識率，與IJB-C的invalid source計數不可互換。

第二組初次QAT job973430在25a-hgpn171初始化DDP時再次遇到NCCL系統錯誤，尚未做任何
optimizer update，dependency973435取消；重送973437排除此節點。此為環境失敗，與模型
量化精度失敗分開記錄。

### Reciprocal QAT提前停止與後續梯度處理

Job973322在20m58s提前失敗，未完成5000updates；最後logged step3050，保留的
`student_final.pt`是step3000。該snapshot的LFW98.2167%、CFP-FP80.0857%、AgeDB88.8333%，
CPLFW4筆、CALFW2筆nonfinite，因此後兩組accuracy=null。原dependency973335取消後，另送
job973464明確評估這份未完成訓練的snapshot，不將它稱為完成的5000-step模型。

失敗訊息僅能確認original-coordinate gradient norm非有限，舊run沒有另存逐項gradient
finiteness，不能回推是FP32 norm overflow或真正非有限gradient。後續norm改用FP64累加，
clipping乘法也以FP64完成後再轉回parameter dtype，避免小coefficient提早下溢為零。
新增選用`SKIP_UNSAFE_GRADIENTS=1`（需`COORDINATE_GRAD_CLIP=1`）：DDP backward完成後
同步檢查，若gradient真的非有限，所有ranks清空gradient並略過整個optimizer update；AdamW
moments、mix schedule與step保持不變。記錄`skipped_gradient_batches`，累計超過100仍停止。
不替換個別gradient數值，也不修補embedding。此為訓練端處理，不更動部署forward或bits。

為了較短的backfill窗口，尚未分配資源的snapshot評估973464已改送973481，time limit從
20分鐘縮至8分鐘（既有folded full IJB-C實測3m54s、CUDA匯出驗證14s）。其完成或失敗後
`afterany:973481`才啟動973483：從step3000權重初始化，純student微調2000updates、
LR2e-6、seed73、eval每1000步，開啟上述gradient guard；重置AdamW moments與LR schedule，
不是精確續接optimizer。輸出`work_dirs/youwei_scheme3_reciprocal_qat_pure_001`，成功後
job973484做CUDA整數驗證與完整IJB-C。部署仍8/12/6/2，沒有extra bits或rescale proxy。

聯合縮放QAT job973437的step1000純student驗證：五組皆無nonfinite fused embeddings，
LFW93.5667%、CFP-FP69.6%、AgeDB71.4667%、CPLFW61.4667%、CALFW80.5833%。
這組當時仍在訓練，尚無完整IJB-C；76項focused regression通過。

### 第一組step3000完整IJB-C結果

Job973481完成（3m21s）：TAR **79.46515314209745%** @ requested FAR1e-4，actual
FAR9.994288612547199e-5。469375來源、938750原圖／flip embeddings、15658489官方pairs
全部保留；43張來源圖有非有限值，原圖35筆、flip18筆，共53筆nonfinite embeddings。
沿用baseline的zero-invalid-source policy，43張來源的貢獻歸零；raw `tar_at_far=null`，
上述分數是`zero_invalid_source_diagnostic_tar_at_far`，沒有zero template。
異常來源43符合≤49，但TAR未達96%，因此`target_achieved=false`。

CUDA匯出／驗證120組masks、51904512個coefficients，全部逐項相符；這表示匯出與QAT的
整數／decoded weights相符，不表示浮點權重編碼前後沒有量化損失，也不是真實密文驗證。
Checkpoint SHA256為`9e07e2a6ed394663470e3125359fece99e8274b54e4611f196fb70d654271d2b`。
Report：`work_dirs/youwei_scheme3_reciprocal_qat_001_ijbc/report.json`，目標判定
`target_96.json`。另兩組的最終結果如下。

### 全部完成：聯合縮放最佳93.1585%，仍未達96%

聯合縮放training973437完成5000updates（32m34s），teacher batches跳過12、unsafe student
batches跳過21。最後小驗證集LFW99.45%、CFP-FP91.5429%、CALFW95.0833%；AgeDB1筆、CPLFW2筆
nonfinite，兩者accuracy=null。Full-IJB-C job973438完成（3m21s）：

- TAR **93.15845988648566%** @ FAR1e-4，actual FAR9.994288612547199e-5。
- **7張nonfinite來源**，原圖7筆、flip4筆，共11筆nonfinite embeddings；無zero template。
- 保留全部469375來源、938750views、23124templates及15658489官方pairs。
- 同baseline將整張invalid來源貢獻歸零；raw `tar_at_far=null`，上述為diagnostic TAR。
- 120組masks、51904512個CUDA整數coefficients驗證通過。
- 異常張數與8/12/6/2 scale等檢查皆通過；只有TAR低於96%，差2.8415個百分點。

交付這份**尚未達標的研究checkpoint**：
`work_dirs/youwei_scheme3_joint_qat_001/student_final.pt`，SHA256
`98e9109dabb8553cd2e9cce54c668c9be5ce08c5ed71e01074f53a85b0fcb751`。
CUDA整數payload為同目錄`coefficients_cuda.pt`，SHA256
`0e270cc3a5d4bff038fa777ed2b273a8e3f00c1c37f17b6262f77094db435755`。
報告在`work_dirs/youwei_scheme3_joint_qat_001_ijbc/report.json`及`target_96.json`。
本輪rescale proxy關閉，沒有執行真實ciphertext RNS/rescale/BTS。

Reciprocal純student微調973483完成2000updates（13m49s），teacher batches跳過3、unsafe
student batches跳過78、nonfinite gradient batches為0；CUDA整數驗證同樣通過。IJB-C973484
完成（3m21s），TAR87.16572071381091%、異常來源277（nonfinite views396），兩項門檻均失敗。
此分支雖改善第一組TAR，數值穩定性變差，不作為達標模型。

76項focused regression通過，Slurm scripts語法及版本化JSON檢查通過；所有作業均已結束。
