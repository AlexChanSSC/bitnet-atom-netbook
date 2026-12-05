# BitNet b1.58 2B4T — 部署與基準報告

- 產生時間 / generated: 2026-12-05 00:14:15 HKT
- 腳本版本 / script: 2.0.0

## 1. 機器 / Machine

```
host      : demolinux-B85-HD3
arch      : x86_64
kernel    : Linux 7.0.0-44-generic x86_64
distro    : Zorin OS 18.2
cpu       : Intel(R) Core(TM) i5-2400 CPU @ 3.10GHz
cores     : 4
flags     :  fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ht tm pbe syscall nx rdtscp lm constant_tsc arch_per
memory    : 7.7Gi total, 5.3Gi available
swap      : 2.0Gi
disk /    : 468G total, 400G free
```

## 2. 工具鏈 / Toolchain

```
gcc       : gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
cmake     : cmake version 3.28.3
git       : git version 2.43.0
march     : -march=native
simd      : AVX=ON AVX2=OFF FMA=OFF F16C=OFF BMI2=OFF SSE4.2=ON
repack    : OFF
jobs      : 4
```

## 3. 原始碼 / Sources

```
bitnet    : 0b341e582afbf9e1011f24744b554c96a3477eb5
llama.cpp : 390c307752ab78fd8189f359d6954c9ba1be74af
repo      : https://github.com/microsoft/BitNet.git (main)
```

## 4. 模型 / Model

```
file      : /home/demolinux/models/bitnet-b1.58-2B-4T/ggml-model-i2_s.gguf
size      : 1187801280 bytes
sha256    : 4221b252fdd5fd25e15847adfeb5ee88886506ba50b8a34548374492884c2162
```

## 5. llama-bench 結果 / Results

設定：prompt 32、gen 16、reps 1、threads 4、batch 64/32

| model                          |       size |     params | backend    | threads | n_batch | n_ubatch |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | ------: | -------: | --------------: | -------------------: |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |       4 |      64 |       32 |            pp32 |          0.73 ± 0.00 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |       4 |      64 |       32 |            tg16 |          0.54 ± 0.00 |

## 6. 備註 / Notes

- I2_S GEMM 需要 AVX2；無 AVX2 時改走純量路徑，GGML_CPU_REPACK 自動關閉。
- BitNet 以 add_subdirectory 引入 llama.cpp，需顯式開啟 LLAMA_BUILD_COMMON / LLAMA_BUILD_TOOLS 才會編出 llama-bench。
- 模型為官方 i2_s GGUF，未使用 PyTorch 轉檔。
- Swap: 2.0Gi；建議 >= 2GB。

## 7. 已知問題 / Known issue

| 平台 | pp (tok/s) | tg (tok/s) | 輸出品質 |
| --- | --- | --- | --- |
| x86_64 / 4 threads（本機實測） | 0.73 | 0.54 | 語意不通 |
| x86_64 / AVX2（對照組） | 22.4 | 5.81 | 正確 |

原始碼層級發現：

- `ggml-cpu-i2s.c` 的 `ggml_gemm_i2_i8_s_interleaved()` 在無 AVX2 時只剩 `GGML_ASSERT(false)`；Release 的 NDEBUG 會編掉它，函式直接回傳且不寫輸出緩衝區。這是非 AVX2 必須關 repack 的原因（本腳本已自動處理）。
- `quants.c` 純量 `ggml_vec_dot_i2_i8_s_1x1()` 原本把 2-bit code 映射成 `{-1,0,1,0}`，但 `mul_mat` 呼叫端又扣一次 `act_sums`（AVX2 用原始 code 0..3）。已改成一致，但輸出仍未恢復。
- 上游 llama.cpp 無法讀這份 GGUF：type id 36 在 fork 是 I2_S，在上游是已移除的 IQ4_NL_4_4。
- 下一階段需要 AVX2 主機驗證，或補一個正確的 128-bit SIMD I2_S kernel。

