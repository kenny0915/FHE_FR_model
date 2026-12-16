# Youwei isotropic model：cyclic DW + CKKS weight QAT

接手來源：[nthuyouwei/adaface-nano4](https://github.com/nthuyouwei/adaface-nano4)，查閱版本
`5f3c7824f1b4581c3fc886124c5249e0ee3bc4da`。`iresnet_iso.py` 保留提供的原始碼；
`student_final.pt` 是本機權重，不放進 Git。

本次 checkpoint：

- SHA256：`f70dd080c7cfa611ecfbd1891aedd9535fee8aa8eb7ac8899fa520c7588e6533`
- `arch_config=c512d24p16k5bs`，24 blocks，512 channels，step 60696。
- RGB、112×112、數值範圍 [-1,1]。原 metadata 的 `act=prelu` 不準確；
  `bs` 實際是 `u * BN(PW1(u))`，stem 沒有 activation。

## 模型與 packing

`cyclic_model.py` 嚴格載入原 checkpoint，將每個 5×5 DW kernel 映射為 64 個循環 taps：

```text
stem → 7×7 → pad 到 8×8（左上 7×7 保留）
block i:
  inp = s0*x[i-1] + s1*x[i-2]
  u = folded_DW_cyclic64(inp)
  g = folded_PW1(u)
  y = inp + folded_gate_PW2(u*g)
24 blocks 後裁回左上 7×7 → 原 BN/FC/features → 512 embedding
```

`h[-(dr*8+dc) mod 64] += original_kernel[dr,dc]`；
`y[t] = sum_j h[j] * x[(t-j) mod 64]`。初始是映射的 25 taps，之後全部 64 taps 都可學習。
這是 flattened 1D cyclic，跨 row 的 wrap 是預期行為。trunk 的 padding 位置全程保留，
包含 PW 量化 leakage；不在每層清零。這會改變原 zero-padding 模型，必須恢復訓練。

CKKS `N=65536`、32768 slots，`slot = spatial*512 + channel`。
每個 DW tap 的 channel vector，以及每個 PW signed diagonal，都沿 64 個 spatial slots 重複。
PW 使用 `d=-511..511` 共 1023 條 signed diagonals，不能先對 512 取模。
量化後零區域可能非零，`packed_pointwise` 用三個 pointwise matrix 表達同一 pixel、
前一 pixel、後一 pixel 的貢獻，與完整 slot rotations 等價。

與既有 research 對照：

- `dw_pw_th_matched/he_check/pm_mask.go`：slot 與 channel-boundary 定義。
- `dw_pw_th_matched/he_check/triple.go`：signed diagonals、G phase、periodic masks。
- `periodic_pt512/go/compact.go`：periodic channel plaintext 的小環嵌入。
- `w8_three_layer_rescale/go/screen.go`：IFFT → scale → integer rounding → FFT。

這裡採用上述 **periodic** plaintext 形式。原 7×7 spatial-validity masks 已隨新 cyclic64
架構移除；舊的 masked 2D compiler plan 不能直接套用新 checkpoint。

## QAT 與三層 scale

預設跨 block 分配：

| layer | bits | scale |
|---|---:|---:|
| PW2[i] | 11 | 2048 |
| DW[i+1] | 11 | 2048 |
| PW1[i+1] | 10 | 1024 |
| 乘積 | 32 | 2^32 |

這是起始配置，尚未證明最佳；可改 `PW2_BITS/DW_BITS/PW1_BITS`，總和必須等於 32。
首 block 的 DW/PW1、尾 block 的 PW2 另列於 `scale_ledger.json`。

BN 使用固定 population statistics，但 affine parameters 可學習。
每次 forward 先 fold BN，PW2 再 fold sigmoid(gate)，然後才量化 effective weights。
sigmoid 只作用於明文參數；encrypted path 只有線性運算與原本的 degree-2 product，
沒有新引入的非多項式 activation，也沒有新增 approximation target/interval。

`CKKSChannelCodec` 的 canonical roots 是 `exp(i*pi*5^j/N)`，指數對 2N 取模。
512-periodic slot vector 在大環只有每 64 個位置一個非零 coefficient：
以 1024-point 小環計算，與 full-N canonical embedding 完全等價。
FP64 encode 後乘 scale，採 **Lattigo math.Round 的 half-away-from-zero**，以 STE 反傳，
再 decode 回模型。不是將 spatial weights 轉成 int8；FP master weights 保留供 optimizer 更新。
實際用於 forward／匯出的 effective weights 在指定 encoder lattice 上。

QAT 模擬 **權重編碼取整**，bias、s0/s1、stem/head 保持 floating point。
此預算不代表整張密文圖已完成 scale alignment：residual、u/g 兩支、bias、
密文乘法、實際模數鏈及 rescale 仍由 HE executor 處理。`q=2^32` 在這裡是使用者指定的
weight-scale 乘積，並非宣稱 2^32 是 CKKS 的 prime modulus。

## 本機輕量驗證

需要 Python 3.10+、PyTorch 2.x、NumPy、pytest；真資料 reader 使用作者環境既有套件。
以下命令在 repo root 執行；不在這台 PC 開完整訓練。

```bash
python -m pytest tests/test_youwei_cyclic_qat.py -q
python -m pytest tests/test_youwei_author_data.py -q
python -m pytest tests/test_youwei_recovery_eval.py -q
python -m youwei_works.verify_encoder --output outputs/youwei_encoder_check.json
python -m youwei_works.smoke_ddp
python -m youwei_works.probe_checkpoint --checkpoint youwei_works/student_final.pt
python -m youwei_works.train_cyclic_qat --smoke --device cpu --stage cyclic --epochs 1 --output outputs/cyclic_smoke
python -m youwei_works.train_cyclic_qat --smoke --device cpu --stage qat --epochs 1 --output outputs/qat_smoke
```

`verify_encoder` 需要 Go，使用 `encoder_check/` 的 Lattigo v6.2.0，直接比較真實
`Encode` 後 inverse-NTT 的 signed coefficients。包含正負 signed masks、DW vectors、
G phase rotations、10/11/32-bit scales 與正負半整數案例，不建立 keys 或 ciphertext。
測試證據保存在 `validation/`。合成圖片僅驗證可執行與 finite，不能代表辨識率。

## Nano4 訓練

已觀察到 IDE 的工作目錄是 `/work/u8798807/FHE_FR_model`。
本機 SSH 無法沿用 IDE 的 keyboard-interactive 登入，因此未透過本機提交 Slurm job。
先在 nano4 已登入的 shell 同步 code；checkpoint 必須另外傳送，Git 不包含它。

```bash
cd /work/u8798807/FHE_FR_model
git pull --ff-only
mkdir -p logs
# 啟用現有、可讀作者 RecordIO 的環境；PYTHON 可指定該環境的 python。
export PYTHON=/path/to/adaface/environment/bin/python
export ADAFACE_REPO=/path/to/adaface-nano4
export DATA_ROOT=/path/to/data
export TEACHER=/work/u8798807/FHE_FR_model/youwei_works/student_final.pt
```

資料 reader 沿用作者的 `distill.data.build_train_dataset`，BGR 輸出在 batch 上翻成 RGB。
不要混用本 repo 其他 trainer 的 channel order。checkpoint 的 original model 作固定 teacher，
以 cosine embedding loss + 0.1 normalized MSE 蒸餾；未建立隨機 AdaFace classifier。

trainer 會明確從 `ADAFACE_REPO` 載入作者的 `dataset`、`distill` 與（若存在）`tools`
套件，支援沒有 `dataset/__init__.py` 的快照，避免誤載本 repo 的 `dataset.py`。
請從新的 Python process 啟動；已載入其他同名套件時會明確報錯。
可先只檢查 reader import，不讀取資料或啟動訓練：

```bash
"$PYTHON" -c 'import os; from youwei_works.author_data import load_author_dataset_builder; print(load_author_dataset_builder(os.environ["ADAFACE_REPO"]))'
```

本 checkout 的 `poly_run10/code` 可作 reader 的來源，但 `poly_run10/model` 是不同架構的
polynomial iResNet 權重，不能替代上述 `c512d24p16k5bs` isotropic checkpoint。
`record_index.py` 支援沒有 key 0 directory header、直接從 key 1 開始的 RecordIO；
仍逐筆讀取真實 labels。第一次由單一 process 建立作者的 index cache，之後 DDP 共用。

第一階段先恢復 cyclic64 模型。2 epochs、實際 LR 1e-4 是可調的初始值：

```bash
export STAGE=cyclic
export OUT=/work/u8798807/experiments/youwei_cyclic64_recovery
sbatch -A <你的Slurm-account> scripts/slurm_train_youwei_cyclic_qat.sh
```

先比較 original 與 cyclic recovery 的真實 face verification 指標、embedding loss 和
每 block range，確認恢復後才開始 QAT。程式不會自動把低品質 recovery 當成功。

第二階段：encoder conformance 檢查通過後啟用 QAT，輸出使用另一個目錄：

```bash
export STAGE=qat
export INIT=/work/u8798807/experiments/youwei_cyclic64_recovery/student_final.pt
export OUT=/work/u8798807/experiments/youwei_cyclic64_qat
export EPOCHS=4
export LR=0.00005
sbatch -A <你的Slurm-account> scripts/slurm_train_youwei_cyclic_qat.sh
```

腳本使用單節點、8 GPUs、96 CPUs、torchrun；不使用登入節點訓練。
`BATCH` 是每 GPU batch（預設 32），LR 不隨 GPU 數暗中調整。
不使用 AMP：convolution 是 FP32、encoder 是 FP64。本版 encoder 已與 Lattigo 核對；修改 codec 後應重跑 conformance。
沒有指定 account，以你的 Nano4 allocation 為準。

`metrics.jsonl` 記錄 loss、grad norm、每 block 的 global max range；`student_final.pt` 保存可 strict reload 的
模型、QAT mode、bits 與 packing metadata，`last.pt` 保存 optimizer/scheduler。
以 `RESUME=$OUT/last.pt` 續跑同一 stage；epoch 數、world size、dataset length 等需相同。
這是 epoch-boundary resume；不宣稱恢復 data-worker 的逐樣本 RNG。
不同 stage 使用新 OUT；腳本拒絕無 RESUME 覆蓋已有 checkpoint 的 OUT。

評估工具可使用 `youwei_works/cyclic_model.py` 的 `iresnet50` factory，必須在 repo root／
設定 `PYTHONPATH`。mode 和 bits 保存在 state_dict，external strict load 不會默默換成預設值。
IJB-C/LFW/CPLFW 等比較使用與 original 相同 preprocessing、pairs、FAR 與 non-finite 規則。
原始合成輸入驗證不代表辨識率；後續真實 verification 試跑結果見下方。

## Cyclic recovery 試跑與五個真實驗證集

`scripts/slurm_recover_eval_youwei.sh` 在 H200 計算節點依序完成 original／未恢復 cyclic64
評估、cyclic recovery、恢復後評估。先用 2 個短 epoch、每 epoch 500 個 batch（共 1000
optimizer steps）試跑；這不等於掃過資料兩遍。設定 `STEPS_PER_EPOCH=0` 才是完整 epoch。
短 epoch 的 scheduler 與 resume 都使用實際 cap，`last.pt` 記錄原資料長度。
直接轉換在真實人臉上可能產生 NaN/Inf；pipeline 預設先用 512 張訓練影像，按 block
依序重校 DW/PW1/PW2 的 population BN statistics（`BN_CALIBRATION_IMAGES`）。
此初始化保留 trainable parameters，後續 BN statistics 仍固定且可 fold；不新增 clipping、
spatial masks 或 encrypted activation。校正資料不包含 verification pairs。
`recovery/student_calibrated.pt` 與 `bn_calibration.json` 保存校正後初始化及 block ranges。
pipeline 再將現有明文 residual gate 的初始增益乘 `INITIAL_GATE_SCALE`（預設 0.5），
作為較保守的初始化；gate 仍可學習，推論圖不增加運算。原始預訓練權重保持不變。

```bash
mkdir -p logs
export PYTHON=/home/u8798807/.conda/envs/face_recog/bin/python
export ADAFACE_REPO=$PWD/poly_run10/code
export DATA_ROOT=$PWD
export VAL_ROOT=$PWD/faces_webface_112x112
export TEACHER=$PWD/youwei_works/student_final.pt
export OUT=$PWD/work_dirs/youwei_cyclic_recovery_pilot_001
export EPOCHS=2 STEPS_PER_EPOCH=500 BATCH=32 LR=0.00001
sbatch -A MST114196 scripts/slurm_recover_eval_youwei.sh
```

新 evaluator 直接讀取 LFW、CFP-FP、AgeDB-30、CPLFW、CALFW 的 `.bin`，JPEG 以 OpenCV
解碼後轉 RGB，數值範圍 [-1,1]，不 resize；預設將原圖和水平翻轉圖的 raw features 相加後
L2 normalize。原模型與 cyclic 模型一律 FP32，關閉 TF32。使用連續 pair 的 ordered 10-fold，
每 fold 只在 train pairs 選 squared-L2 threshold（[0,4)、間隔 0.01），再在 test pairs 報分。
scorer 已與作者 `evaluate_utils.evaluate` 逐 fold 核對；有 NaN、Inf 或 zero embedding 時
accuracy 為 null，不把替換後的值當成有效辨識率。這五組是 verification accuracy，並非 IJB-C FAR/TAR。

輸出 `original.json`、`cyclic_init.json`、`recovered.json` 包含 checkpoint／資料 SHA256、
fold 分數、non-finite 計數與各 block range；`recovery/` 保存訓練 loss、設定與 checkpoint。
預設只做水平翻轉，`CROP_PROB=0` 關閉作者 reader 預設的隨機裁切；曾觀察到隨機裁切的
流程曾出現 original teacher 的 NaN。teacher 或 student 非有限時都停止更新並保存
各 rank 的 `failure_rank_*.json`，不略過影像。如果後續 epoch 中止，pipeline 仍評估上一個
完整 epoch 的 checkpoint；請檢查 `training_status.json` 與 report 的 `checkpoint_step`，
不能把這種情況當成完成全部計畫更新。
`initialized.json` 額外評估 BN／gate 初始化後、尚未 SGD 更新的 checkpoint，分辨初始化和訓練的影響。
也可單獨執行：

```bash
"$PYTHON" -m youwei_works.evaluate_verification --checkpoint "$TEACHER" --mode original --data "$VAL_ROOT" --output outputs/youwei_original_verification.json
"$PYTHON" -m youwei_works.evaluate_verification --checkpoint "$OUT/recovery/student_final.pt" --mode cyclic --data "$VAL_ROOT" --output outputs/youwei_recovered_verification.json
```

### 2026-11-27：1000-step pilot 結果

Slurm job `874663` 完成，8×H200、global batch 256、2×500 steps、LR 1e-5、512 張
training-face BN calibration、初始 gate gain ×0.5、無隨機裁切；QAT 關閉。共 256,000
image presentations，不是兩個完整 dataset epochs。補充初始化對照評估 job 為 `874673`。

| 驗證集 | Original | BN/gate 初始化 | Recovery 1000 steps |
|---|---:|---:|---:|
| LFW | 99.80% | 66.95% | 79.70% |
| CFP-FP | 95.23% | 61.67% | 60.31% |
| AgeDB-30 | 97.70% | 54.72% | 58.70% |
| CPLFW | 91.33% | 54.52% | 57.32% |
| CALFW | 96.02% | 56.38% | 65.58% |

初始化與 recovery 的五組輸出皆為 finite；直接轉換、未校正的 cyclic64 則有 13.9–22.8%
non-finite embeddings，故其辨識率標為無效。訓練 loss 由 1.0835 降至 0.9582，五組
macro mean accuracy 由初始化 58.85% 升至 64.32%，仍低於 original 96.02%，CFP-FP 也下降。
這次試跑完成了數值穩定化和實際評估，但尚未恢復原辨識能力，不進入 QAT。

完整摘要（含 SHA256、設定、失敗嘗試與 non-finite 計數）：
[`validation/recovery_pilot_20261127.json`](validation/recovery_pilot_20261127.json)。
本機 checkpoint 與完整各 fold 報告位於
`work_dirs/youwei_cyclic_recovery_bn512_gate05_nocrop_20261127/`；模型權重不進 Git。

## Progressive block recovery

`train_progressive_recovery.py` 從原始 checkpoint 的 mapped cyclic weights 開始，不做全網 BN
重校或 gate 縮小。固定原 stem/head，對每個 block 的完整 8×8 輸出加 relative MSE target
（原 teacher 的 7×7 特徵 pad 成 8×8）。padding 是 training loss 的 target，forward 不清零。
先用 teacher states 作各 block 的輸入，再將輸入逐漸混入 student states，最後完全使用 student。
所有 block 都有自己的蒸餾梯度，避免只靠最後 embedding loss 才修正早期誤差。

預設 1000 local steps、4000 mixing ramp steps、5000 pure-student steps，AdamW LR 1e-4。
每 1000 steps 用 standalone cyclic model 評估五組 validation；不將 teacher-forced forward
的分數當成模型辨識率。以各組與原模型的最差 accuracy gap 選 `student_best.pt`，預設各組
不低於 original 超過 0.5 個百分點時提早結束。這五組用於 validation 選模。

teacher 非有限 batch 在所有 ranks 同步略過並計數，不修補或使用壞 target；student 或
gradient 非有限則停止。checkpoint 只含正常 cyclic64 model，無 teacher 或額外推論運算。

```bash
export REFERENCE=$PWD/work_dirs/youwei_cyclic_recovery_bn512_gate05_nocrop_20261127/original.json
export OUT=$PWD/work_dirs/youwei_progressive_recovery_001
sbatch -A MST114196 scripts/slurm_progressive_youwei_recovery.sh
```

仍需設定上面的 `PYTHON/ADAFACE_REPO/DATA_ROOT/VAL_ROOT/TEACHER`，並先建立 `logs/`。
測試：`python -m pytest tests/test_youwei_progressive_recovery.py -q`。

### 2026-11-27：已接近 original accuracy

Training job `874736` 在第 1000 步達到五組各自距 original ≤0.5 個百分點的門檻，因此
在 local block distillation 階段提早結束，沒有繼續 mixing ramp。所有分數都由獨立的
pure cyclic64 forward 得到，非 teacher-forced training forward。另一個 GPU job `874745`
在新的 process strict reload `student_best.pt`，五組所有 10-fold 分數與訓練內評估完全相同。

| 驗證集 | Original | Progressive cyclic64 | 差距（百分點） |
|---|---:|---:|---:|
| LFW | 99.80% | 99.72% | -0.08 |
| CFP-FP | 95.23% | 94.80% | -0.43 |
| AgeDB-30 | 97.70% | 97.57% | -0.13 |
| CPLFW | 91.33% | 91.17% | -0.17 |
| CALFW | 96.02% | 95.95% | -0.07 |
| Macro mean | 96.02% | 95.84% | -0.18 |

五組 62,000 個 fused embeddings 全部 finite 且非零；24 個 DW kernels 都是 `[512,64]`，
stem/head 與 original 的 tensor state 完全相同。推論不需要 teacher、teacher forcing 或新增
spatial masks，非線性仍是原 degree-2 product。QAT 尚未啟用。
訓練期間一個帶有 non-finite teacher target/state 的 global batch 被同步略過，未用於更新。
這五組是 validation 選模條件；不宣稱獨立測試集或 ciphertext accuracy。

Checkpoint：`work_dirs/youwei_progressive_recovery_001/student_best.pt`（不進 Git）。
SHA256：`4de3ea026f6a972f92c3323e718d8f35ab35a6f2cecf8d38d7e8b9b767450502`。
完整設定、各 fold 分數、range/gradient metrics 與驗證證據：
[`validation/progressive_recovery_20261127.json`](validation/progressive_recovery_20261127.json)。

## Recovered cyclic64 的 QAT

以 recovered float cyclic64 作固定 teacher，`--stage qat` 對 CKKS 編碼取整後的 weights 做
同樣的 block 蒸餾。teacher 的中間特徵是完整 8×8 live grid，不會再次 pad 或清零；stem/head
保持浮點且固定。PW2/DW/PW1 scale bits 沿 checkpoint 的 11/11/10 配置，總和仍為 32。
每次 validation 的 standalone forward 保持 QAT 開啟；`evaluate_verification` 預設保留 saved
mode，可用 `--qat on` 測直接量化，或明確用 `--qat off` 作浮點診斷。

啟動前需要本機 encoder conformance 證據；檢查會比對 codec 名稱與 `fft_qat.py` SHA256，
不以舊報告默認新的 codec 已驗證。encoder 為 FP64、convolution 為 FP32，沒有 AMP/TF32。

```bash
PATH=/usr/local/go/bin:$PATH OMP_NUM_THREADS=2 "$PYTHON" -m youwei_works.verify_encoder --output outputs/youwei_encoder_check_linux.json
export STAGE=qat
export TEACHER=$PWD/work_dirs/youwei_progressive_recovery_001/student_best.pt
export REFERENCE=$PWD/work_dirs/youwei_progressive_recovery_001/verification_reloaded.json
export ENCODER_EVIDENCE=$PWD/outputs/youwei_encoder_check_linux.json
export INIT=$PWD/work_dirs/youwei_qat_equalization_001/student_equalized.pt
export OUT=$PWD/work_dirs/youwei_progressive_qat_new
export STEPS=5000 LOCAL_STEPS=1000 RAMP_STEPS=2000 EVAL_EVERY=500 LR=0.00001
sbatch -A MST114196 scripts/slurm_progressive_youwei_recovery.sh
```

仍需設定 `PYTHON/ADAFACE_REPO/DATA_ROOT/VAL_ROOT`。輸出的 QAT checkpoint 保留 mode/bits，
匯出整數 coefficients 前可用下方工具再次 strict load。

QAT 前可用 `search_quant_equalization` 在訓練影像上選擇等價的參數尺度：`u'=a*u`、
`g'=b*g`，PW2 的 weights 除以 `a*b`，所以浮點 block 輸出不變。只修改既有 BN/PW
參數，不改 scale bits、codec、運算圖或 polynomial degree。校正報告記錄各 block gains、
weight rounding error 與 product range gain；不代表已驗證 ciphertext noise/rescale。

QAT trainer 會讀取初始化 checkpoint 的 `equalization` metadata。對 `theta'=c*theta`
的參數，同步使用 `LR'=c*LR`、`eps'=eps/c`、`weight_decay'=weight_decay/c`，避免小 BN
affine parameters 被共用 LR 過度更新。此座標補償已通過 AdamW 單步浮點等價測試。
可用 `INIT=/path/to/student_equalized.pt EVAL_INIT=1` 先量測等價初始化的 PTQ，再啟動 QAT。

### 2026-11-27：QAT 與整數匯出完成

直接將 recovered float 開啟 weight rounding，62,000 個 fused embeddings 中有 165 個
non-finite，五組 accuracy 都無效。先以 64 張 training faces 搜尋等價尺度（job `875414`），
校正樣本的浮點 embedding 最大差為 0，各 block 平均量化 NMSE 從 0.102869 降至
0.001467。校正只改現有參數，PW2 weight gain 為 8–64 倍，product range gain 為
1/64–1/8；完整密文的誤差傳播與 scale alignment 仍需另外驗證。

下表皆使用相同資料與 ordered 10-fold protocol；PTQ 與 QAT 評估都確實開啟 weight rounding。

| 驗證集 | Recovered float | 等價尺度 PTQ，尚未訓練 | QAT 2500 steps |
|---|---:|---:|---:|
| LFW | 99.72% | 99.70% | 99.77% |
| CFP-FP | 94.80% | 94.49% | 94.36% |
| AgeDB-30 | 97.57% | 97.35% | 97.08% |
| CPLFW | 91.17% | 91.00% | 91.07% |
| CALFW | 95.95% | 95.95% | 95.85% |
| Macro mean | 95.84% | 95.70% | 95.62% |

QAT job `875478` 使用 8×H200、global batch 256、base LR 1e-5 與座標補償 AdamW，
在第 2500 步達到每組距 **recovered float cyclic64** 不超過 0.5 個百分點的門檻並提早結束。
並非相對 original spatial model 全部達到此門檻：CFP-FP 與 AgeDB-30 距 original 分別
為 -0.8714、-0.6167 個百分點。五個 non-finite teacher global batches 同步略過，未計入
2500 次 optimizer updates。訓練在 mixing ramp 結束前停止，所有辨識率都用 standalone
student forward 評估。另一組 LR 1e-4 在 3500 步也達標，但 macro mean 較低。

主要改善來自等價尺度初始化；本次 QAT 的 macro mean 與最差組別 gap 都沒有超越等價尺度
PTQ。因此保留兩個模型供比較，不能把初始化帶來的恢復歸功於 QAT 訓練。

- QAT checkpoint：`work_dirs/youwei_progressive_qat_equalized_adamw_lr1e5_001/student_best.pt`。
  SHA256：`47e7846e824cfa234f02111573bf2bf35a09ffaf05e8abbbda83792c753d9cdb`。
- 等價尺度 PTQ baseline：`work_dirs/youwei_qat_equalization_001/student_equalized.pt`；
  評估時須用 `--qat on`，checkpoint 本身保留浮點模式。
- 整數 payload：QAT 目錄下的 `coefficients.pt`；核對報告為 `integer_export_check.json`。

新的 GPU process（job `875602`）strict reload QAT checkpoint，保留 saved QAT mode，五組
所有 folds 分數及 thresholds 與訓練內評估完全一致；62,000 個 fused embeddings 全部 finite
且非零。24 個 DW kernels 為 `[512,64]`，stem/head 與 float teacher 完全相同。
72 層共 51,855,360 個整數係數逐一核對通過，decode 後與 QAT forward 的 effective weights
差為 0；codec 另通過 Lattigo 的 48 cases、49,152 coefficients、零 mismatches 檢查。
相關本機輕量測試 38 項通過。

這是 CKKS **weight-encoding rounding** 的 QAT 結果，未量化 activations，也未執行完整
ciphertext inference 或 noise/rescale 評估。這五組用於調參與選模，不是獨立 held-out test。
完整設定、各次試跑、所有 fold 分數及匯出 hashes 見
[`validation/qat_20261127.json`](validation/qat_20261127.json)。權重與整數 payload 不進 Git。

## 完整 IJB-C 評估

`evaluate_ijbc.py` strict load checkpoint，預設保留 saved QAT mode。以原始 loose crops 的
五點 similarity alignment 取得 112×112 RGB，再用 FP32（無 AMP/TF32）提取原圖和水平
翻轉特徵。相加後保留 feature norm、乘 faceness，template 內先取每個 media 的平均，
再加總 media、對 template 做 L2 normalization，最後以 cosine 評估全部官方 pairs。
TAR 使用實際 FAR 不超過指定值的最高 empirical TAR，不選較接近但超標的 ROC point。

```bash
mkdir -p logs
export PYTHON=/home/u8798807/.conda/envs/face_recog/bin/python
export CHECKPOINT=$PWD/work_dirs/youwei_progressive_qat_equalized_adamw_lr1e5_001/student_best.pt
export IJBC_ROOT=$PWD/ijb/IJBC
export OUT=$PWD/work_dirs/youwei_ijbc_qat_new
sbatch -A MST114196 scripts/slurm_eval_youwei_ijbc.sh
```

8 GPUs 各自處理不重複的連續資料 shard，包含最後不足一個 batch 的影像，rank 0 聚合並
評估完整資料。`report.json` 記錄 TAR、實際 FAR、checkpoint／metadata hashes、原圖與
翻轉圖的 non-finite embeddings 數、受影響的來源影像／templates／pairs 數。
`invalid_sources.csv` 保存各壞來源及其 orientation；原始兩個 views 以 `.npy` shards 保存，
另保存 template features、ids 與全部 pair scores，均不進 Git。

若任一 view 非有限、融合後非有限／為零，先從未修改的輸出計數，再將該來源的整個貢獻
設為零作診斷；保留全部 templates 與 pairs。此時 `tar_at_far` 為 null，另報
`zero_invalid_source_diagnostic_tar_at_far`，不將替換後分數當成完全有效模型的 TAR。
`embedding_counts.json` 會在 template scoring 前寫出。輕量測試：
`python -m pytest tests/test_youwei_ijbc.py -q`。

### 2026-11-27：完整 QAT IJB-C 結果

Job `875713` 在 8×H200 完成（2 分 48 秒），checkpoint 為上述 2500-step QAT best，
saved QAT mode 保持開啟。共 469,375 張來源影像、938,750 個原圖／翻轉 embeddings，
23,124 templates、15,658,489 pairs（19,557 genuine、15,638,932 impostor）。

- Non-finite embeddings：原圖 7、翻轉 11，合計 **18 個**。
- 受影響來源：**15 張**；融合後 non-finite 15 個，融合後 zero embeddings 0 個。
- 受影響 templates 15 個，涉及 12,061 組 pairs；聚合後 zero templates 0 個。

以下是將 15 張異常來源的整個特徵貢獻歸零後的 **診斷 TAR**，保留全部官方 templates
及 pairs。原始未修改 embeddings 含有 non-finite，故其 `tar_at_far` 為 null。

| Requested FAR | 診斷 TAR | Actual FAR |
|---|---:|---:|
| 1e-6 | 82.2468% | 9.59145e-7 |
| 1e-5 | 91.6143% | 9.97511e-6 |
| 1e-4 | 95.1015% | 9.99429e-5 |
| 1e-3 | 97.1621% | 9.99940e-4 |
| 1e-2 | 98.3484% | 9.99998e-3 |

輸出位於 `work_dirs/youwei_ijbc_qat_001/`。逐筆回讀原始 shards 已核對異常來源及
orientation 計數，全部 pair scores 為 finite，所有報告的 actual FAR 都未超標。
完整報告、metadata hashes 與 15 筆異常來源清單：
[`validation/ijbc_qat_20261127.json`](validation/ijbc_qat_20261127.json)。
這是明文 QAT 模擬評估，並非 ciphertext inference。

### IJB-C 96% 目標的續訓

後續目標為 **TAR ≥96% @ FAR=1e-4，non-finite 來源影像少於 50 張**；沿用 baseline
的整個異常來源貢獻歸零政策、保留全部官方 pairs。原圖與翻轉 embeddings 的失敗數另報，
不將它們與來源張數混用。`ijbc_target.py` 會核對完整資料覆蓋、QAT 開啟、TAR、實際 FAR、
零 template 數及至多 49 張異常來源，不以五組小型 verification sets 取代完整 IJB-C。

```bash
python -m youwei_works.ijbc_target --report /path/to/ijbc/report.json --output outputs/ijbc_target.json
```

`train_progressive_recovery.py` 也支援 original spatial float teacher 直接指導 QAT student。
teacher 的 7×7 block targets 僅在 loss 中 pad，student trunk 的 64 個位置始終保留。
續訓可用 `INITIAL_MIX=1 NO_EARLY_STOP=1` 從完整 student forward 開始，避免達到五組
verification tolerance 就提早結束；trainer 的 `status.json/target_achieved` 只表示這個
五組 early-stop 條件，IJB-C 是否達標須另用上述工具判定。

`SCREEN_STUDENT_BATCHES=1` 在進入 DDP forward/backward 前，以 no-grad 預檢實際 loss，
遇到不安全 batch 時所有 ranks 同步略過、明確計數，不修補壞 target/output，也不做
optimizer update；超過 100 個不安全 student batches 則停止。此流程只影響訓練，IJB-C
評估仍完整計入每張影像。`SEED`、`FEATURE_WEIGHT`、`EMBEDDING_WEIGHT` 可由 Slurm 環境指定。

`TRAIN_HEAD=1` 可聯合訓練既有 `bn2/fc/features` readout affine parameters，適應量化後
的 trunk features。stem 與所有 population BN statistics 保持固定，readout 仍是原本的
浮點線性 head，未增加推論運算、mask 或 polynomial degree。預設 `TRAIN_HEAD=0`，
保留原先固定 stem/head 的行為。每個新試跑均使用新的 `OUT`。

### 2026-11-27：已達到 IJB-C 96% 目標

選出的 cyclic64 QAT checkpoint（第 1000 步）在新的 GPU process、完整 IJB-C 上得到
**TAR 96.0372% @ FAR=1e-4**，實際 FAR 為 `9.9942886125e-5`，non-finite 來源
**7 張**（原圖 3、翻轉 4，合計 7 個 augmented embeddings），符合少於 50 張的條件。
零 fused embeddings 與零 templates 都是 0。沿用 baseline 的整個異常來源貢獻歸零政策，
保留全部 469,375 張來源、23,124 templates、15,658,489 官方 pairs。

| 模型 | TAR @ FAR=1e-4 | Non-finite 來源 | Non-finite augmented embeddings |
|---|---:|---:|---:|
| 原始 spatial float control | 96.0679% | 11 | 14 |
| 已接受的 QAT baseline，11/11/10 | 95.1015% | 15 | 18 |
| 達標 QAT，6/16/10 | **96.0372%** | **7** | **7** |

相較 QAT baseline 提升 **0.9357 個百分點**。其他 FAR 的 TAR 為：1e-6：86.3323%、
1e-5：93.6187%、1e-3：97.4638%、1e-2：98.3638%。以上是允許異常來源歸零的診斷
TAR；原始未修改 embeddings 仍有 7 張異常，因此報告的 unmodified `tar_at_far` 為 null。

選出模型的訓練鏈為：初始 progressive recovery 1000 步、pure-student recovery
1000 步、另一個 seed 的 recovery 2000 步，再做新的尺度校正及 QAT 1000 步。
最終 QAT 使用 original spatial float teacher、8×H200、global batch 256、LR 5e-6、
feature loss weight 0.25、embedding loss weight 1、NMSE weight 0.1、seed 46，始終為
完整 student forward。採用等價尺度座標的 AdamW 與 gradient clipping；後者以
`grad(theta)=c*grad(theta')` 衡量，避免不同參數尺度改變 clipping 的意義。
最後 1000 QAT updates 中同步略過 1 個 non-finite teacher batch，student batch 未略過。

主要改動是將 **PW2/DW/PW1 的 encoder scale bits 從 11/11/10 改為 6/16/10**：
scales 為 64、65536、1024，跨 block 的三層乘積仍為 `2^32`。這是 encoder scales，
不是 int6/int16/int10 的 weight storage。64 張 seeded training faces（無 IJB-C 影像）
的等價尺度校正保持浮點 embedding 差為 0，平均 block quantization NMSE 從
0.00138693 降至 0.00026018。最大 raw PW2 weight gain 為 4096。
選出模型的 stem、head、所有 population BN statistics 與 original 完全相同；
24 個 DW kernels 維持 `[512,64]`，推論無 teacher、額外 masks 或新增 polynomial degree。

- 模型：`work_dirs/youwei_ijbc_qat_budget_6_16_10_001/student_final.pt`。
  SHA256：`72691b1c5ffcbf877f399e4a6fd1cfbe4d2412d5fd55c1fd0a6df260bfcd5338`。
- 與評估 CUDA backend 一致的整數 payload：同目錄的 `coefficients_cuda.pt`。
- 獨立完整評估：`work_dirs/youwei_ijbc_qat_budget_6_16_10_001_final/report.json`。
- 目標判定與完整試跑紀錄：
  [`validation/ijbc_target96_20261127.json`](validation/ijbc_target96_20261127.json)。

Training job `876373`、獨立 IJB-C job `876378`、CUDA integer export/check job `876477`
都完成。Lattigo 檢查涵蓋 6/10/11/16/32-bit scales 與 1/128/8192 slot gains：
240 cases、245,760 coefficients 零 mismatches。CUDA 匯出的 72 層、51,855,360 個係數、
effective weights 及 FP biases，與 CUDA QAT runtime 逐一完全一致。相關 progressive
訓練測試 16 項、IJB-C／目標測試 7 項通過。

這個配置的 raw PW2 weights 較大；完整 ciphertext noise、modulus chain、branch scale
alignment 與 rescale 尚未驗證。仍是 CKKS weight-encoding rounding 模擬，bias、skip、
stem/head 為浮點。IJB-C 用於調參與選模，不是未接觸的 held-out test。

## 匯出整數 coefficients

```bash
# 在 GPU 計算節點，使用與本次 accuracy evaluation 相同的 CUDA folding backend。
python -m youwei_works.export_ckks --device cuda --checkpoint /path/to/qat/student_final.pt --output outputs/youwei_coefficients_cuda.pt
python -m youwei_works.verify_integer_export --checkpoint /path/to/qat/student_final.pt --coefficients outputs/youwei_coefficients_cuda.pt --output outputs/youwei_integer_check.json
python -m youwei_works.export_ckks --conformance-vector --output outputs/encoder_vector.npz
```

CPU 評估的模型可使用預設 `--device cpu`；verifier 預設跟隨 payload 的 `folding_device`。
BN/gate folding 的浮點 backend 必須與 accuracy evaluation 一致。本次 CPU/CUDA audit
發現 68 個係數位於不同的 rounding 邊界、FP bias 最大差為 4.47e-8，因此達標版本交付
CUDA payload；不要以 CPU 重算的 coefficients 代替它來宣稱完全重現 CUDA 分數。

整數匯出含每層 1024-coefficient payload、stride=64、scale、DW offset／PW signed diagonal
順序、FP bias、model state 與 encode rounding error 統計。full polynomial 在
`coeff[k*64]` 放 compressed coefficient，其餘係數為零。
匯出 PW masks 為 G=0；executor 依 triple-hoisting schedule 做 plaintext automorphism／預旋轉。
這些 integer payload 不是已做 RNS/NTT 的 HE runtime 檔。

## 28-bit weight-scale 版本：1D cyclic 與雙線性 QAT 等價轉換

`ScaleBudget` 現在接受明確的 `total_bits`，預設仍為 32；checkpoint 的三個
`_scale_bits` 在 strict reload 時決定其總和。Calibration 可傳
`--pw2-bits 4 --dw-bits 15 --pw1-bits 9 --total-bits 28`，不會默默覆寫已儲存的 QAT 預算。

對現有 `u * PW1(u)` block，另有不需新增訓練的精確等價轉換：

| 權重 encoder | 原版 bits / scale | 新版 bits / scale | folded weight 變化 |
|---|---|---|---|
| PW2 | 6 / 64 | 2 / 4 | ×16 |
| DW | 16 / 65536 | 20 / 1048576 | ÷16 |
| PW1 | 10 / 1024 | 6 / 64 | ×16 |
| 三層 scale 乘積 | 2^32 | 2^28 | |

以 `u'=u/16`、`PW1'=16*PW1`、`PW2'=16*PW2`，保留 PW1/PW2 的 folded bias，
DW folded bias 同除以 16，則 `g'=g`，整個 residual branch 不變。
各層 `effective_weight * encoder_scale` 相同，因此 round 前係數、整數係數也相同；
QAT forward 仍實際執行 encode/round/decode，沒有關閉量化。原本 master weights 到
encoder lattice 的量化誤差保留，並非原始 weights 可以無損編碼。

這個等價式要求 `2*DW_bits + PW1_bits + PW2_bits` 不變；這裡前後都是 48，
因為 DW 結果在雙線性乘積中用到兩次。**三層 weight-scale 乘積改為 2^28，不代表
完整 ciphertext graph 的模數、rescale 或實際計算成本降低 4 bits**。Bias、skip、
stem/head 仍為浮點，ciphertext noise／branch alignment／modulus chain 尚未驗證。
沒有新增 inference 運算、mask 或多項式近似；原本 degree-2 product 不變。

GPU 節點可重現轉換、64 張訓練影像逐位比較、全整數係數比較與 CUDA export：

```bash
PYTHON=/home/u8798807/.conda/envs/face_recog/bin/python \
ADAFACE_REPO=$PWD/poly_run10/code DATA_ROOT=$PWD \
CHECKPOINT=$PWD/work_dirs/youwei_ijbc_qat_budget_6_16_10_001/student_final.pt \
OUT=$PWD/work_dirs/youwei_ijbc_qat_budget28_2_20_6_001 \
PW2_BITS=2 DW_BITS=20 PW1_BITS=6 TOTAL_BITS=28 \
sbatch -A MST114196 scripts/slurm_rebase_youwei.sh
```

`OUT` 必須是新目錄。`rebase_qat_budget.py` 保留來源 QAT 訓練 provenance，
`scale_rebase.additional_training_steps=0` 明確記錄此版未新增 optimizer updates。
已存在的 equalization gains 會合成新 gains，供日後以正確參數座標繼續 QAT。

### 完整 IJB-C 結果（2026-12-01）

Job `898711` 完成 CUDA 轉換、strict reload 與整數匯出比對；job `898718` 獨立載入
新 checkpoint 並完成全量 IJB-C。**TAR=96.03722452318863% @ requested FAR=1e-4**，
actual FAR=`9.994288612547199e-5`，與舊版相同；原圖 non-finite 3、flip 4、
unique non-finite source images **7**，zero templates=0，達到少於 50 張的條件。

仍採 baseline 的整張 invalid source contribution 歸零規則，保留全部 469,375 sources、
23,124 templates 與 15,658,489 official pairs。Raw unmodified TAR 因有 7 張異常而為 null；
上述數值記錄於 `zero_invalid_source_diagnostic_tar_at_far`。所有 template embeddings、
template IDs 及完整 pair scores 與 32-bit-budget baseline 逐項完全一致。

- 新版模型：`work_dirs/youwei_ijbc_qat_budget28_2_20_6_001/student_final.pt`。
  SHA256：`40d090be550b993a6a25313088801bdaf44c31cb612cfabd61f2401364ed6eb9`。
- CUDA 整數 payload：同目錄的 `coefficients_cuda.pt`。
  SHA256：`c3dd96f0f4cf09ffec104340fb53e88f9aba4d7a4db781245a78d0c7e29c5517`。
- Full IJB-C：`work_dirs/youwei_ijbc_qat_budget28_2_20_6_001_final/report.json`，
  同目錄 `target_96.json` 的 `target_achieved=true`。
- 版本化完整報告：
  [`validation/ijbc_target96_budget28_20261201.json`](validation/ijbc_target96_budget28_20261201.json)。

CUDA 驗證覆蓋 72 層、51,855,360 個整數係數，匯出整數 decode 後與新版 QAT runtime
完全一致，並與來源模型的整數係數完全相同。64 張 seeded training faces 的 embeddings
在轉換及 strict reload 後逐位一致。Lattigo v6.2.0 的 2/6/20/28-bit encoder 檢查共
192 cases、196,608 coefficients，零 mismatches。Cyclic/QAT/progressive 測試 36 項、
IJB-C 測試 7 項通過；Slurm scripts 通過 shell syntax 檢查。

這是原版 QAT 模型的等價 28-bit weight-scale 配置，**未新增 QAT optimizer updates**。
初步 4/15/9-bit calibration（job `898655`）與額外 float recovery（job `898656`）
均完成，但未用於此交付模型，也未宣稱其 IJB-C 成績。

### Folded-mask 小樣本與 SAM4 HE 排程

見 [SAM4 HE 評估與實驗](he_sam4/README.md)，包含小樣本 A/B、執行器與 rescale 重現指令。

### 方案③的 weighted-sum → 單一 DW QAT

見 [GPU 訓練交接與部署要求](scheme3_weighted_sum_qat.md)。

### Folded-mask QAT 訓練與四項共用預算

`FoldedQATNet` 保留 1D cyclic DW 與 learned weighted skip。四項預算為
`b_skip + b_DW + b_PW1 + b_PW2 = 28`；首組採 **17/3/6/2**。
兩套 `DW*s0`、`DW*s1` masks 各以 `2^(17+3)=2^20` encode/round，
PW1/PW2 scales 分別為 `2^6`、`2^2`，乘積為 `2^28`。
這裡 **DW 不會獨立用 2^3 encode**，而是與 skip 共同形成一次編碼的 folded mask。
Residual branch 的兩個 skip masks 另以 `2^17` 編碼，依自己的支路做對齊。

`budget` 保留來源模型的 DW20/PW1-6/PW2-2 reference 設定；實際四項部署帳本另存
`weighted_scale_budget`，須以後者解讀。預設與 Go `foldedDW` 相同，先取得來源 QAT
DW 的 decoded weights，再乘上 s0/s1，兩套 folded masks 分別編碼。
這項 source DW projection 是權重的預處理，不是額外一次 HE plaintext multiplication。
可用 `--folded-raw-dw` 比較直接摺疊 master weights 的版本。

訓練器 `--stage qat --folded-masks` 啟用此圖；新增 checkpoint format
`youwei-cyclic-folded-qat-v1` 與 persistent `_folded_spec`，strict reload 會核對 policy。
`export_ckks`／`verify_integer_export` 支援兩套 DW、兩套 skip 及 PW1/PW2 masks，
24 blocks 共 **144 組**。DW bias 只加一次，skip weights 也接受 STE 梯度。

`--rescale-proxy-bits 28` 額外在 W12 的 PW1、平行 U、product 及 skip 操作位置，
對 channel-fastest packed messages 做 encode/round/decode；BTS 切點的 U 使用 39-bit
message scale。**這是固定 scale 的明文 message rounding surrogate，不是真實 ciphertext
RNS rescale，也沒有模擬 key switching 或 BTS polynomial error**；不能宣稱和動態 HE
scale 排程逐項一致。省略此旗標可得到只有 folded weight encoding 的對照組。
新版 QAT 不會默認變更已存在的 HE executor；舊 `export_probe` 會拒絕新 format，
避免將 unfolded golden 誤用為 folded checkpoint 的 HE 對照。

### Folded encoding QAT 首組達標（2026-12-04）

從 `youwei_ijbc_qat_budget28_2_20_6_001/student_final.pt` 起跑，保留 weighted skip，
以原始 spatial FP 模型為 teacher。四項共用 bits 為 **skip/DW/PW1/PW2=17/3/6/2**，
兩套 folded DW masks 的實際 scale 均為 `2^20`。1000 updates、global batch256、
LR2e-6、feature/cosine/embedding-NMSE weights0.25/1/0.1；stem/head 與所有 BN
population statistics 保持原樣，s0/s1 可從 folded DW 與 residual skip 兩路學習。

完整 IJB-C：**TAR96.04745104054814% @ requested FAR1e-4**，
actual FAR=`9.994288612547199e-5`；non-finite 原圖7、flip4、unique source images11，
zero templates=0。保留全部469375 sources、23124 templates、15658489 pairs，沿用
baseline 的整張 invalid source contribution 歸零規則。原始 unmodified TAR 因有11張
異常而為 null，以上數值是 `zero_invalid_source_diagnostic_tar_at_far`。

- 模型：`work_dirs/youwei_folded28_encoding_001/student_final.pt`。
  SHA256：`093eed0856e286f9270d3814088a856e7b47e65af0412f3f1f8bb580a1075f8a`。
- CUDA 整數 payload：同目錄 `coefficients_cuda.pt`。
  SHA256：`0c85afca28e4669c29810fb2012e6e8f711b0856e574cf69a40fbec53e76b6cd`。
- Full IJB-C：`work_dirs/youwei_ijbc_folded28_encoding_001/report.json`；
  同目錄 `target_96.json` 包含四項 scale 檢查，`target_achieved=true`。
- 詳細報告：[`validation/folded_qat_result_20261204.json`](validation/folded_qat_result_20261204.json)。

Training968686、IJB-C968690、CUDA export/check968763 均完成。
144組、53477376個整數係數與新版 CUDA runtime 完全一致，包含新增的兩套DW及兩套skip
masks。Lattigo2/3/6/17/20/28-bit scale檢查共288cases、294912coefficients，零mismatches。
初次focused測試49項通過，補上四項scale目標判定後的folded/IJB-C regression14項通過，
合計50項不同測試；Slurm shell syntax通過。

**此達標模型的 message-rounding proxy 關閉，不能據此宣稱真實HE rescale/BTS已驗證。**
另有 `youwei_folded28_proxy_001`（training968697，full-IJB-C dependency968699）
進行28-bit明文message-roundtrip對照，啟動／狀態紀錄見
[`validation/folded_qat_training_20261204.json`](validation/folded_qat_training_20261204.json)。
其成績需與上述 encoding-only 達標結果分開記錄。Trainer `status.json` 的
`target_achieved=false` 指停用的五組小驗證集early-stopping；完整IJB-C目標以
`target_96.json` 為準。

## 固定直接 skip 的恢復實驗

`UnweightedQATNet` 使用 `inp=current+previous`，第一層 previous=0，
`out=inp+PW2(DW(inp)*PW1(DW(inp)))`，bias 與 BN/gate folding 同原版。
`s0/s1` 從 module、optimizer 及 checkpoint state 完全移除；沒有隱藏的
skip mask、平均除以2或額外可學習 residual scale。1D cyclic64 與既有 degree-2
product 保留。新 format 為 `youwei-cyclic-unweighted-qat-v1`，strict loader
要求 `skip_mode=current_plus_previous`、`skip_parameters=false`。

先以 `--stage cyclic --unweighted-skip` 做 FP 恢復，利用既有 training-only
teacher forcing 從局部 block supervision 漸進到完全使用 student states。
驗證及匯出始終使用純 current+previous forward，不使用 teacher activations。
只有在 FP 辨識率恢復後才 calibration/QAT；PW2/DW/PW1 三個 encoder bits
總和為28，沒有第四項 skip scale，整數匯出為每block三組共72組。

另提供 `initialize_unweighted.py` 與 `slurm_initialize_youwei_unweighted.sh`：
以256張 seeded MS1M訓練影像的 teacher states，對每層擬合
`target-current-previous` 的 ridge affine mapping。透過原有DW identity tap、
PW1常數1、PW2與BN affine參數實現初始線性分支，沒有新增inference operation；
後續DW/PW1/PW2仍可學習既有quadratic function。此初始化用於改善直接替換skip
後的數值穩定性，不代表保證保留準確率。Calibration不使用驗證集影像。

兩組起點都必須做獨立小驗證集及完整IJB-C，目標仍為TAR>96%@FAR1e-4、
non-finite source images<50。FP/QAT與teacher-forcing比例會保存在各checkpoint及
報告，不能將teacher-forced的training loss當作純推論的辨識率。
三層encoder scale乘積為2^28，尚不代表已驗證完整HE RNS/rescale/BTS排程。

第一個直接替換／teacher-forcing恢復試跑 `968904` 在step4631附近達到100個
unsafe student batches後停止；step2500的五組純推論皆為非有限輸出，不能報accuracy。
256張訓練影像的affine初始化在純推論沒有non-finite，但mean embedding cosine僅約0.0073，
因此也不能當作已保留辨識率。兩者作為恢復困難的實驗證據保留，不取代weighted baseline。

另加入 **training-only skip transition**：固定來源s0/s1作為training wrapper的buffers，
以alpha從0逐步變成1：`(1-alpha)*(s0*current+s1*previous)+alpha*(current+previous)`。
它不在student模型的state中，不能匯出為inference skip。alpha=0與原weighted模型相同，
alpha=1與純直接相加模型相同，兩端均有測試。若增加alpha的preflight不安全，先在
前一個安全alpha繼續訓練；不以修補非有限值進行backprop。實際alpha及hold次數寫入metrics、
checkpoint及status。驗證始終跑純直接相加圖，並不使用當下training alpha。

`scripts/slurm_unweighted_youwei_pipeline.sh` 可依序執行20k FP updates（12k skip
transition，其餘為純直接skip）、完整IJB-C、三層28-bit calibration、2k QAT、完整IJB-C
與CUDA integer export/check。**只有FP的純直接skip在完整IJB-C達到TAR>=96%、
invalid source images<50，才自動開始QAT**；未達標會保存float assessment並停止該流程。
FAR與來源歸零政策同baseline。QAT初始PW2/DW/PW1 bits=2/20/6，沒有skip scale。
此流程的stage checkpoints分別在`RUN_ROOT/float`、`RUN_ROOT/qat`；最終score在
`float_ijbc/report.json`、`qat_ijbc/report.json`，不把FP與QAT分數混為一談。

本輪紀錄見 [`validation/unweighted_skip_recovery_20261204.json`](validation/unweighted_skip_recovery_20261204.json)。
兩個後續恢復試跑均已提前失敗，沒有跑滿預定steps：

- affine恢復968995（5m39s）：最後logged step3850，之後gradient總L2 norm為non-finite，
  `clip_grad_norm_(error_if_nonfinite=True)`停止。最後儲存的checkpoint實際是step2000，
  五組純forward驗證有1960/62000個non-finite fused embeddings：LFW47、CFP-FP1065、
  AgeDB540、CPLFW128、CALFW180；accuracy皆為null。IJB-C969015因依賴失敗而取消。
- 逐步移除權重969013（2m39s）：step1207時unsafe student batches累積到101而停止；
  最後logged step1200的skip transition只有0.1，尚未到純直接skip。未到第一次checkpoint，
  完整IJB-C與條件式QAT均未執行。

目前仍沒有成功恢復的unweighted accuracy／完整IJB-C結果，也沒有unweighted QAT成果。
失敗發生在FP恢復，不能歸因於QAT量化，也不能將weighted/folded模型的96%以上TAR
當成這個新架構的成績。已驗證的weighted folded-mask baseline仍為
TAR96.04745104054814%@FAR1e-4、11張non-finite source images。

## 單次DW的weighted-sum QAT與等價縮放（2026-12-05）

新路徑保留weighted skip，先算`m_t=Q8(s0)*current+Q8(s1)*previous`，再做一次1D cyclic64
DW；skip/DW/PW1/PW2固定8/12/6/2 bits、共28 bits。模型code為
[`weighted_sum_qat.py`](weighted_sum_qat.py)，完整HE排程與啟動方法在
[`scheme3_weighted_sum_qat.md`](scheme3_weighted_sum_qat.md)。

[`search_weighted_sum_equalization.py`](search_weighted_sum_equalization.py)做不改浮點函數的
DW/PW1/PW2參數縮放，再以正式encoder精度QAT。Reciprocal及聯合校準的完整浮點embedding
最大差異皆0；平均block NMSE依序從0.310639降至0.104936、0.0459132。
這些是MS1M訓練影像的局部誤差，不能當成IJB-C辨識率。

本輪訓練、匯出驗證及完整IJB-C均已結束；所有分數沿用baseline的zero-invalid-source
scoring，保留469375來源及15658489官方pairs：

| 模型 | TAR%@FAR1e-4 | 異常來源圖 | Nonfinite原圖/flip embeddings |
|---|---:|---:|---:|
| 原folded baseline（兩次DW） | 96.0475 | 11 | 11 |
| Reciprocal QAT，step3000 snapshot | 79.4652 | 43 | 53 |
| Reciprocal＋2000步純student微調 | 87.1657 | 277 | 396 |
| DW/PW1/PW2聯合縮放QAT，step5000 | **93.1585** | **7** | **11** |

新模型最高TAR93.1585%，異常來源7張符合≤49，距96%仍差2.8415個百分點，尚未達標。
該checkpoint為`work_dirs/youwei_scheme3_joint_qat_001/student_final.pt`；權重編碼四項仍是
8/12/6/2，120組masks、51904512個整數coefficients的CUDA驗證通過。76項focused tests通過。
此為權重編碼QAT與明文IJB-C，尚未做真實ciphertext rescale/BTS驗證。
所有checkpoint路徑、job依賴與結果記錄在
[`validation/scheme3_equalization_20261205.json`](validation/scheme3_equalization_20261205.json)。

## 方法②：每block兩個共用dyadic skip scalars

新增[`dyadic_skip.py`](dyadic_skip.py)，將每個channel的skip改成每block共用兩個`n/2^b`
scalars。24blocks共48個skip參數；常數mask在scale2^b時只有一個整數DC coefficient，
額外skip編碼誤差為0。仍保留一次1D cyclic DW及同一份m_t residual，結構變更需要重新適應。

先以MS1M訓練圖擬合初始化，做1/16格點的FP恢復，再比較4/16/6/2與8/12/6/2兩套總28-bit
QAT；包含CUDA整數驗證及完整IJB-C。設定、實作與驗收說明見
[`block_dyadic_skip_qat.md`](block_dyadic_skip_qat.md)。88項測試及Lattigo336cases通過；
這些是程式與encoder驗證，尚未宣稱新架構的TAR達標。
第一輪已完成：FP恢復TAR95.6946%、異常來源7；4/16/6/2 QAT為95.4134%、10；
8/12/6/2 QAT為91.8904%、15。兩組QAT都通過120組masks與48個exact DC scalar masks驗證，
但尚未達96%。固定scalar微調完成：FP95.8071%、QAT95.4236%；訓練資料head對齊後QAT
95.4697%、異常來源10張，仍未達標。101項focused tests與Lattigo432cases通過。
接續比較較佳FP重新QAT與3/17/6/2配置；source、設定與完整結果入口：
[`validation/block_dyadic_skip_20261205.json`](validation/block_dyadic_skip_20261205.json)。
較佳FP重新4/16/6/2 QAT完成：95.5361%；original-teacher head對齊後95.5668%，兩者異常來源11張。
3-bit skip浮點恢復為95.8276%、異常來源7張；3/17/6/2 QAT已完成為**95.6895%**、
異常來源10張、nonfinite views14個，目前方法②最好但仍未達96%。
後續original-teacher head對齊提高至**95.7202%**、異常計數不變；訓練標籤metric版本
反而降至95.6282%，不採用。低feature weight與輕微影像增強的兩臂微調974345/974346進行中。
另備有MS1M訓練身分標籤的既有FC metric校準，仍須獨立IJB-C確認；目前106項測試通過。
兩組追加微調已完成：無新增強95.7304%；lowres／photo各5%為**95.7407%**，
後者10張異常來源／17個nonfinite views，為目前最佳但未達96%。下一輪加入訓練時的
frozen identity-prototype CosFace loss；分類器不進inference backbone。111項focused tests通過。

身分監督兩組也已完成，最新最佳為**95.7867% @ FAR1e-4**、10張異常來源／17個nonfinite
views，模型`work_dirs/youwei_block_dyadic_qat3_proto02_002/student_final.pt`，尚未達96%。
目前接續測試可離線摺疊的channel-state gauge，保留主要current skip的通道差異再擬合
兩個shared scalars；模型仍只做一次DW，總28-bit scale。實作與驗證見
[`channel_state_gauge_qat.md`](channel_state_gauge_qat.md)，118項focused tests通過。
精簡最新入口：[`validation/block_dyadic_skip_latest.json`](validation/block_dyadic_skip_latest.json)。

## 32-bit scale納入vector skip encoding（2026-12-16）

改從原32-bit、TAR96.0372%的checkpoint開始，先試一次DW，skip/DW/PW1/PW2=8/16/6/2。
兩套per-channel skip及trunk三組bias都納入encoding QAT。若完整IJB-C TAR<96%，
再執行兩套folded DW的條件式fallback；不沿用來源accuracy當新成績。
Stem/head boundary PT與真正ciphertext排程尚未納入本輪QAT，詳見
[`encoded_skip32_qat.md`](encoded_skip32_qat.md)。

完整IJB-C結果已確認：一次DW **95.8071%**（4張invalid來源、8個nonfinite views），
folded DW **96.0219%**（4張invalid來源、4個nonfinite views），actual FAR皆為9.9943e-5。
Folded版達到本輪trunk encoding QAT目標，模型為
`work_dirs/youwei_encoding32_folded_dw_002/student_final.pt`；完整CUDA係數驗證通過。
兩版均保留全部官方pairs並沿用異常來源貢獻歸零政策，尚非完整ciphertext結果。
版本化報告見[`validation/encoded_skip32_20261216.json`](validation/encoded_skip32_20261216.json)。
