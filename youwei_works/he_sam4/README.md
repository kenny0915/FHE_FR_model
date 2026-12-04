# Youwei SAM4 HE 評估與 folded-mask 實驗

此目錄提供現行 W12 SAM4 Q27/P5 executor、共用 rescale 排程，以及
零額外 BTS normalization 的 block 2–4 診斷程式。使用 N = 65,536、
28/39-bit moduli，模數固定在 [profile.json](profile.json)。

## Folded-mask 小樣本

從 repo 根目錄執行，使用 Python、PyTorch、NumPy、OpenCV 和 scikit-image。
IJB-C 目錄需包含 `meta` 與 `loose_crop`。

```text
python -m youwei_works.folded_mask_ablation --checkpoint path/to/student_final_28.pt --data path/to/IJBC --output artifacts/folded_mask_ablation.json
python -m youwei_works.folded_mask_ablation --checkpoint path/to/student_final_28.pt --data path/to/IJBC --raw-folded --output artifacts/folded_mask_ablation_raw.json
```

固定抽 64 正對和 256 負對，涵蓋 128 張不同來源影像。凍結權重時，
直接相加 `current + prev` 使 128 張皆出現非有限輸出。保留 weighted
skip 並以 2²⁴ 的 scale 編碼兩套 folded DW masks，與原版同為 98.44%
TAR，觀測 FAR 0.78125%。實驗包含 folded fake-quant 梯度檢查。
完整 IJB-C 與微調後準確度需另外評估。
[原 QAT DW 權重的對照](../validation/folded_mask_skip_ablation.json) ·
[DW master 權重的對照](../validation/folded_mask_skip_ablation_raw.json)

## 建置和執行 HE

需要 Go 1.24 以上、Git 和 Python。launcher 取得已鎖定的
Lattigo v6.2.0，並套用 [RNS patch](lattigo-v6.2.0-rns.patch)。
修補涵蓋 gadget product 暫存區隔，以及 ModDown 與 rescale 的
canonical residues。離線環境可用 `--lattigo-source` 指定乾淨的
v6.2.0 原始碼。建置資產預設放在 `artifacts/he_sam4`。

```text
python youwei_works/he_sam4/run_he.py --build-only
python youwei_works/he_sam4/run_he.py -- -mode prepare -boot-cache artifacts/he_sam4/boot -out artifacts/he_sam4/probe_run
```

可用既有的 full QAT export，或用一張已對齊、範圍在 [-1,1] 的
RGB CHW `(3,112,112)` NumPy 檔匯出小型診斷資料。

```text
python -m youwei_works.he_sam4.export_probe --checkpoint path/to/student_final_28.pt --input-npy path/to/image.npy --output artifacts/he_sam4/prefix_export
python youwei_works/he_sam4/run_he.py -- -mode folded-probe -root artifacts/he_sam4/prefix_export -boot-cache artifacts/he_sam4/boot -out artifacts/he_sam4/probe_run -folded-from 4 -folded-state-log 28 -folded-bts-u-log 39
```

延後 activation rescale 的 28-bit 實驗可加
`-folded-delayed-product -folded-state-log 23.5 -folded-state-step 3.5 -folded-boost-log 6 -folded-bts-u-log 39`。
加寬線性 rescale primes 的實驗可加
`-folded-wide-linears -folded-state-log 35 -folded-bts-u-log 33`。
兩組皆用預設的 block 2–4。完整推論的 `-mode run` 使用既有 full
export，需有完整 `weights`、`golden`、`export_summary.json`
以及 `boundary_plan.json`，並使用 Windows DPAPI 保護續跑金鑰。

## Rescale 排程

- **W12 基準。** 密文乘積後消耗自己的 q。接著
  PW2 → DW → PW1 共用一顆 q，於 PW1 後 rescale。
  BTS 維持 block 1、4、7、10、13、16、19、22 八個切點。
- **隔離的零 normalization 診斷。** 保留 weighted skip，兩路
  folded DW masks 分別作用在 current 與 previous。先以既有 q
  對齊四個 BTS operands，再由 L3 直接進 S2C。

| Block 2–4 的 HE 方案 | DW/PW1 rotations | 額外 normalization | Block 4 殘差相對 RMSE |
| --- | --- | ---: | ---: |
| 全 28-bit，將乘積 rescale 延後到下一個 PW1 後 | L9/L7/L5 | 0 | 0.587% |
| 加寬 q4、q6、q8，保留原 rescale 位置 | L8/L6/L4 | 0 | 0.382% |

診斷採用凍結權重與重新加密的段首 QAT 殘差，實際跑完 BTS。
混合位寬診斷在 L3 接回現有 BTS 參數和快取。獨立 W6 profile、
八個切點的整網路精度與新參數的安全性仍待驗證。
